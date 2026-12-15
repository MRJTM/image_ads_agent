#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CTR RM v5 模型 / 训练入口单测（CPU + 合成小数据；不读真实数据、不联网）。

spec §5 点名要覆盖的四项：
  缺失 id 走默认 embedding        test_missing_id_default_embedding
  文本开关三种组合                test_switch_combos_modules（三臂 × 五种 text = 15 组）、test_ocr_branch_consumes_ocr_text
  val 选模逻辑                    test_best_tracker_select_lr、test_train_one_val_selection_scripted
  scores 落盘对齐                 test_train_one_scores_alignment、test_cli_three_arms_end_to_end（score 子命令逐位复现）
另有：结构表 ↔ 实例化模型对账、全 mask 行的 NaN 安全、pairwise BCE、harness 对接、CLI 三臂端到端、学习 sanity。

跑法：python3 code/reward/ctr/tests/run_v5_tests.py            （data + model 一起跑，torch 只 import 一次）
      python3 code/reward/ctr/tests/test_v5_model.py -v         （只跑这一份）
"""
import contextlib
import dataclasses
import io
import json
import math
import os
import re
import shutil
import sys
import unittest
import unittest.mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CTR_PLAN = os.path.dirname(HERE)
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.data import dataset_v5 as DS  # noqa: E402
from code.reward.ctr.eval import eval_harness_v5 as H  # noqa: E402
from code.reward.ctr.train import train_ctr_rm_v5 as TV  # noqa: E402
from code.reward.ctr.tests import v5_synth as SY  # noqa: E402

torch = None      # setUpClass 里 import（FUSE 上冷启动慢，一个进程只做一次）
M = None          # model_v5
COMBOS = [(i, t) for i in DS.INPUTS for t in DS.TEXT_MODES]
MODS = ("vision", "title_proj", "plan_sent", "ocr_sent", "plan_tok", "ocr_tok", "tok_emb")
SEED_FILES = ["ckpt.pt", "done.json", "metrics.json", "scores_test.npz", "scores_val.npz",
              "train_log.jsonl", "val_log.jsonl"]


def expect(cfg):
    """按开关的语义推出「该有哪些模块」（独立于实现里 if 的写法）。"""
    tok = cfg.use_tokens and (cfg.use_plan or cfg.use_ocr)
    return {"vision": cfg.use_vision, "title_proj": cfg.use_title, "plan_sent": cfg.use_plan and cfg.use_sent,
            "ocr_sent": cfg.use_ocr and cfg.use_sent, "plan_tok": cfg.use_plan and cfg.use_tokens,
            "ocr_tok": cfg.use_ocr and cfg.use_tokens, "tok_emb": tok and cfg.tok_scratch,
            "tok_table": tok and not cfg.tok_scratch}


def batch_keys(ex):
    return ({"ids"} | ({"n_img", "vision", "vision_mask"} if ex["vision"] else set()) | ({"title"} if ex["title_proj"] else set())
            | ({"plan_sent", "plan_sent_mask"} if ex["plan_sent"] else set()) | ({"ocr_sent", "ocr_sent_mask"} if ex["ocr_sent"] else set())
            | ({"plan_tok", "plan_tok_mask"} if ex["plan_tok"] else set()) | ({"ocr_tok", "ocr_tok_mask"} if ex["ocr_tok"] else set()))


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def load_ck(path):
    return torch.load(path, map_location="cpu", weights_only=False)


class ModelBase(SY.SynthBase):
    """合成 split + 按开关缓存的 V5Data（.data(inputs, text)）+ 两个开关都给对的模型。"""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._D = {}

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        global torch, M
        torch = DS._torch()
        torch.set_num_threads(4)
        from code.reward.ctr.model import ctr_rm_v5
        M = ctr_rm_v5

    def setUp(self):
        super().setUp()
        torch.manual_seed(0)
        self._D = {}

    def data(self, inputs="both", text="A+B", ocr=False):
        if (inputs, text, ocr) not in self._D:
            self._D[inputs, text, ocr] = SY.make_data(self.S, inputs, text, ocr=ocr).to("cpu")
        return self._D[inputs, text, ocr]

    def model(self, inputs="both", text="A+B", ocr=False, **cfg_over):
        D = self.data(inputs, text, ocr=ocr)
        cfg = dataclasses.replace(D.cfg, **cfg_over) if cfg_over else D.cfg
        return D, M.CTRRewardModelV5(cfg, tok_table=D.tok_table)


# ====================================================================== 模型
class TestModel(ModelBase, unittest.TestCase):

    def test_structure_table_matches_model(self):
        """structure_table（不建模型的纯算术）必须与实例化模型的张量逐项对上——参数量表拿去汇报，不能和真模型对不上。"""
        for inputs, text in COMBOS:
            with self.subTest(inputs=inputs, text=text):
                D, m = self.model(inputs, text)
                rows, summ = DS.structure_table(D.cfg)
                tot = sum(p.numel() for p in m.parameters())
                self.assertEqual((summ["n_params_trainable"], m.n_params, tot), (tot, tot, tot))
                self.assertEqual(sum(r["params"] for r in rows if r["trainable"]), tot)
                self.assertTrue(all(p.requires_grad for p in m.parameters()))
                got = {}
                for r in rows:
                    if r["trainable"]:
                        got[r["branch"]] = got.get(r["branch"], 0) + r["params"]
                got["title_proj"] = got.pop("title", 0)
                got = {k: v for k, v in got.items() if v}                           # 没建的分支不出现（与 branch_params 同口径）
                self.assertEqual(got, m.branch_params())
                for f in D.id_fields:
                    r = [x for x in rows if x["branch"] == "id_emb" and x["name"] == f][0]
                    emb = m.id_emb[f]
                    self.assertEqual((r["card"], r["rows"], r["out"], r["params"]),
                                     (D.cards[f], D.cards[f] + 1, D.dims[f], emb.weight.numel()))
                    self.assertEqual((tuple(emb.weight.shape), emb.weight.dtype), ((D.cards[f] + 1, D.dims[f]), torch.float32))
                n_sent = int(m.title_proj is not None) + int(m.plan_sent is not None) + int(m.ocr_sent is not None)
                n_tok = int(m.plan_tok is not None) + int(m.ocr_tok is not None)
                fused = D.cfg.emb_dim + (D.cfg.vision_out if m.vision is not None else 0) + D.cfg.sent_out * n_sent + D.cfg.tok_out * n_tok
                self.assertEqual((m.fused_dim, m.mlp[0].in_features, summ["fused_dim"], rows[-1]["in"]), (fused, fused, fused, fused))
                id_in = sum(D.dims.values()) + int(m.num_in)
                self.assertEqual((m.struct_proj.in_features, summ["id_in"]), (id_in, id_in))
                self.assertEqual(summ["n_params_id_emb"], sum(e.weight.numel() for e in m.id_emb.values()))
                buf = dict(m.named_buffers())
                self.assertEqual("tok_table" in buf, expect(D.cfg)["tok_table"])
                self.assertEqual(summ["n_frozen_values"], buf["tok_table"].numel() if "tok_table" in buf else 0)
                self.assertEqual(sum(r.get("n_values", 0) for r in rows), summ["n_frozen_values"])
                if "tok_table" in buf:
                    self.assertEqual((tuple(buf["tok_table"].shape), buf["tok_table"].dtype, buf["tok_table"].requires_grad),
                                     ((SY.V_ROWS, SY.V_DIM), torch.bfloat16, False))
                self.assertEqual(summ["n_params_tok_emb"], m.tok_emb.weight.numel() if m.tok_emb is not None else 0)
                self.assertEqual(m.structure(), (rows, summ))                       # 模型自己报的就是这张表
                self.assertEqual(DS.V5Config.from_dict(json.loads(json.dumps(D.cfg.to_dict()))), D.cfg)
                self.assertEqual(D.cfg.use_num, inputs in ("img", "both"))

    def test_missing_id_default_embedding(self):
        """缺失 / 未见过的 id 取值 → 下标 0 = 默认向量：它是可学的（有梯度、会被更新），且只有走默认行的 unit 用到它。"""
        D, m = self.model("both", "B", id_init_std=0.5)
        self.assertIsNone(m.id_emb[D.id_fields[0]].padding_idx)
        for f in D.id_fields:
            e = m.id_emb[f]
            self.assertEqual(float(e.weight[0].abs().sum()), 0.0)                  # 默认行从 0 起步
            self.assertGreater(float(e.weight[1:].abs().sum()), 0.0)
        U = D.units
        j = D.id_fields.index("l1_vertical_tag")
        miss = [i for i in D.train_units if U.raw["l1_vertical_tag"][i] == ""]    # train 里取值缺失的（__NULL__）
        self.assertTrue(len(miss) >= 3)
        self.assertTrue((D.id_ix[miss, j] == 0).all())
        self.assertTrue((D.id_ix[[i for i in D.train_units if U.raw["l1_vertical_tag"][i]], j] > 0).all())
        for f in ("campaign_id", "creative_id", "aweme"):                          # val / test 的全新取值 → 默认行
            self.assertTrue((D.id_ix[np.concatenate([D.val_units, D.test_units]), D.id_fields.index(f)] == 0).all())

        pick = np.unique(np.concatenate([D.train_units[:40], miss[:5]])).astype(np.int64)
        b = D.unit_batch(torch.from_numpy(pick))
        ids = b["ids"]
        m.train()
        m.score_units(b).sum().backward()
        for k, f in enumerate(D.id_fields):
            g = m.id_emb[f].weight.grad
            used = set(ids[:, k].tolist())
            has = set(torch.nonzero(g.abs().sum(1) > 0).flatten().tolist())
            self.assertTrue(has <= used, f)                                      # 没被用到的行：梯度为 0
            self.assertEqual(0 in has, 0 in used, f)                             # 用到了默认行：它就有梯度
            self.assertTrue(torch.isfinite(g).all())
        m.eval()
        with torch.no_grad():                                                    # 改默认行 → 只有走默认行的 unit 变分
            s0 = m.score_units(b)
            m.id_emb["l1_vertical_tag"].weight[0].add_(1.0)
            s1 = m.score_units(b)
        d0 = ids[:, j] == 0
        self.assertTrue(d0.any() and (~d0).any())
        self.assertTrue((s1[d0] != s0[d0]).all())
        self.assertTrue(torch.equal(s1[~d0], s0[~d0]))
        bv = D.unit_batch(torch.from_numpy(D.val_units.astype(np.int64)))
        with torch.no_grad():
            v0 = m.score_units(bv)
            m.id_emb["campaign_id"].weight[0].add_(1.0)                          # val 的 campaign 全没见过 → 全部变
            self.assertFalse((m.score_units(bv) == v0).any())
            v1 = m.score_units(bv)
            m.id_emb["campaign_id"].weight[3].add_(1.0)                          # train 见过的行：val 分数不受影响
            self.assertTrue(torch.equal(m.score_units(bv), v1))
        before = {f: e.weight.detach().clone() for f, e in m.id_emb.items()}
        m.train()
        m.score_units(b).sum().backward()
        torch.optim.AdamW(m.parameters(), lr=0.1, weight_decay=0.0).step()
        for k, f in enumerate(D.id_fields):
            after = m.id_emb[f].weight
            used = set(ids[:, k].tolist())
            self.assertEqual(torch.equal(after[0], before[f][0]), 0 not in used, f)   # 用到了默认行 → 它被更新；没用到的行原样
            rest = [r for r in range(1, after.shape[0]) if r not in used]
            self.assertTrue(torch.equal(after[rest], before[f][rest]), f)        # 没用到的行原样

        # 字面版 padding_idx=0：默认向量恒零、不学
        m2 = M.CTRRewardModelV5(dataclasses.replace(D.cfg, missing_learnable=False, id_init_std=0.5))
        self.assertTrue(all(e.padding_idx == 0 for e in m2.id_emb.values()))
        m2.train()
        m2.score_units(b).sum().backward()
        torch.optim.SGD(m2.parameters(), lr=0.1).step()
        for f in D.id_fields:
            self.assertEqual(float(m2.id_emb[f].weight.grad[0].abs().sum()), 0.0)
            self.assertEqual(float(m2.id_emb[f].weight[0].abs().sum()), 0.0)
        self.assertGreater(sum(float(e.weight[1:].abs().sum()) for e in m2.id_emb.values()), 0.0)

    def test_switch_combos_modules(self):
        """三臂 × 五种 text：该有的模块有、不该有的没有；V5Data 给的 batch 键与模型要的恰好一致；ckpt 往返一致。"""
        for inputs, text in COMBOS:
            with self.subTest(inputs=inputs, text=text):
                D, m = self.model(inputs, text)
                ex = expect(D.cfg)
                for name in MODS:
                    self.assertEqual(getattr(m, name) is not None, ex[name], name)
                self.assertEqual("tok_table" in dict(m.named_buffers()), ex["tok_table"])
                need = {"title_proj" if k == "title" else k for k, v in D.need.items() if v}
                self.assertEqual(need, {k for k, v in ex.items() if v and k not in ("tok_table", "tok_emb")})   # 数据侧装载的 = 模型侧要的
                parts = {p for n, _ in m.named_modules() for p in re.split(r"[._]", n.lower())}
                self.assertTrue(parts.isdisjoint({"query", "onehot", "hash", "age", "agenorm"}), sorted(parts & {"query", "onehot", "hash", "age"}))   # query 分支 / one-hot / hash / age_norm 已删
                u = torch.from_numpy(D.train_units[:8].astype(np.int64))
                b = D.unit_batch(u)
                self.assertEqual(set(b), batch_keys(ex))
                self.assertEqual(b["ids"].dtype, torch.int64)
                m.eval()
                with torch.no_grad():
                    s = m.score_units(b)
                    sa, sb = m(b, D.unit_batch(u + 1))
                    sv = m.score_units(D.unit_batch(torch.from_numpy(D.val_units.astype(np.int64))))   # 没见过的 id 也能算
                for x in (s, sa, sb, sv):
                    self.assertEqual(x.dim(), 1)
                    self.assertTrue(torch.isfinite(x).all())
                self.assertEqual((tuple(s.shape), tuple(sa.shape), tuple(sb.shape)), ((8,), (8,), (8,)))
                if ex["tok_emb"]:
                    self.assertEqual((m.tok_emb.padding_idx, m.tok_emb.num_embeddings), (0, D.cfg.tok_vocab + 1))
                if ex["plan_tok"]:
                    self.assertIsInstance(m.plan_tok.proj, torch.nn.Identity if D.cfg.tok_scratch else torch.nn.Linear)
                sd = m.state_dict()
                self.assertNotIn("tok_table", sd)
                m2 = M.CTRRewardModelV5(D.cfg, tok_table=D.tok_table)
                m2.load_state_dict(sd, strict=True)
                m2.eval()
                with torch.no_grad():
                    self.assertTrue(torch.equal(m2.score_units(b), s))
        # 三种文本组合是三种不同的结构：A = token 级 ×2，B = title / plan / OCR 句子级 ×3，A+B = 两样都有（C 与 A 同宽）
        f = {t: self.model("both", t, ocr=True)[1].fused_dim for t in DS.TEXT_MODES}
        self.assertEqual(f, {"A+B": 128 + 256 + 5 * 128, "A": 128 + 256 + 2 * 128, "B": 128 + 256 + 3 * 128,
                             "C+B": 128 + 256 + 5 * 128, "C": 128 + 256 + 2 * 128})
        self.assertEqual(f["A+B"], f["A"] + f["B"] - (128 + 256))                # = A ∪ B（id + vision 两边都有）
        self.assertEqual(self.model("both", "A+B", ocr=False)[1].fused_dim, 128 + 256 + 3 * 128)
        D = self.data("both", "A+B", ocr=True)
        m3 = M.CTRRewardModelV5(json.loads(json.dumps(D.cfg.to_dict())), tok_table=D.tok_table)   # 纯 dict 也能复原结构
        self.assertEqual((m3.fused_dim, m3.n_params), (f["A+B"], self.model("both", "A+B", ocr=True)[1].n_params))
        with self.assertRaisesRegex(ValueError, "frozen token table"):
            M.CTRRewardModelV5(self.data("both", "A").cfg)                       # 路径 A 不给表 → 明确报错
        with self.assertRaises(ValueError):
            M.CTRRewardModelV5(self.data("both", "A").cfg, tok_table=torch.zeros(5, 7))
        D = self.data("img", "A+B")                                               # img 臂没有 token 分支：不需要表也建得起来
        m4 = M.CTRRewardModelV5(D.cfg, tok_table=D.tok_table)
        self.assertIsNone(D.tok_table)
        self.assertNotIn("tok_table", dict(m4.named_buffers()))
        self.assertTrue(all(p.requires_grad for p in m4.parameters()))

    def test_ocr_branch_consumes_ocr_text(self):
        """OCR 分支吃的是 OCR 文本（token 缓存的 ocr 列 / OCR 句子向量），不是 plan：换掉 mask 只影响有 OCR 的 unit，梯度到得了。"""
        c = DS.load_token_cache(self.S["tokens"])
        rows = DS.cache_rows_for(c, self.S["awemes"])
        u = torch.from_numpy(self.data("both", "A", ocr=True).train_units.astype(np.int64))
        for text in ("A", "A+B", "C+B", "C"):
            with self.subTest(text=text):
                D, m = self.model("both", text, ocr=True)
                b = D.unit_batch(u)
                has, has_plan = b["ocr_tok_mask"].any(1), b["plan_tok_mask"].any(1)
                self.assertTrue(has.any() and (~has).any() and has_plan.any())
                both = has & has_plan
                self.assertLess((b["ocr_tok"][both] == b["plan_tok"][both]).all(1).float().mean(), 0.05)
                if not D.cfg.tok_scratch:
                    L = b["ocr_tok"].shape[1]
                    r = rows[D.u_aw[D.train_units]]
                    self.assertTrue(np.array_equal(b["ocr_tok"].numpy(), c["ocr_ids"][r, :L].astype(np.int64)))
                    emb = m.embed_tokens(b["ocr_tok"], b["ocr_tok_mask"])
                    self.assertEqual((tuple(emb.shape), emb.dtype), (tuple(b["ocr_tok"].shape) + (SY.V_DIM,), torch.float32))
                    mk = b["ocr_tok_mask"]
                    self.assertTrue(torch.equal(emb[mk], D.tok_table[b["ocr_tok"][mk]].float()))
                m.eval()
                with torch.no_grad():
                    s0 = m.score_units(b)
                    b2 = dict(b)
                    b2["ocr_tok_mask"] = torch.zeros_like(b["ocr_tok_mask"])
                    s1 = m.score_units(b2)
                self.assertTrue(torch.equal(s1[~has], s0[~has]))                   # 本来就没有有效 token 的 unit 不受影响
                self.assertGreater((s1[has] != s0[has]).float().mean(), 0.9)
                m.train()
                m.score_units(b).sum().backward()
                g = m.ocr_tok.pool.score[0].weight.grad
                self.assertTrue(torch.isfinite(g).all() and float(g.abs().sum()) > 0)
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
        D, m = self.model("both", "B", ocr=True)                                            # 句子级同理
        b = D.unit_batch(u)
        has = b["ocr_sent_mask"].any(1)
        self.assertTrue(has.any() and (~has).any())
        self.assertNotEqual(b["ocr_sent"].shape[-1], b["plan_sent"].shape[-1])
        m.eval()
        with torch.no_grad():
            s0 = m.score_units(b)
            b2 = dict(b)
            b2["ocr_sent_mask"] = torch.zeros_like(b["ocr_sent_mask"])
            s1 = m.score_units(b2)
        self.assertTrue(torch.equal(s1[~has], s0[~has]))
        self.assertGreater((s1[has] != s0[has]).float().mean(), 0.9)
        m.train()
        m.score_units(b).sum().backward()
        g = m.ocr_sent.pool.score[0].weight.grad
        self.assertTrue(torch.isfinite(g).all() and float(g.abs().sum()) > 0)

    def test_masked_pool_nan_safety(self):
        """全被 mask 的行（没字的图 / 空 OCR）前向反向都得是有限值；被 mask 的位置不参与；空行换成可学 empty 向量。"""
        torch.manual_seed(1)
        x = torch.randn(3, 5, 8)
        mask = torch.tensor([[1, 1, 0, 0, 0], [0, 0, 0, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
        self.assertTrue(torch.isnan(torch.softmax(torch.full((1, 3), float("-inf")), 1)).all())     # 旧式 softmax(-inf) = NaN
        p = M.MaskedAttentionPool(8, 4)
        out = p(x, mask)
        self.assertTrue(torch.isfinite(out).all())
        out.sum().backward()
        self.assertTrue(all(torch.isfinite(q.grad).all() for q in p.parameters()))
        x2 = x.clone().masked_fill(~mask[..., None], 100.0)                          # mask 掉的位置改多大都不影响
        self.assertTrue(torch.equal(p(x2, mask), out.detach()))
        with torch.no_grad():                                                        # 与手算的 masked attention 一致
            s = p.score(x).squeeze(-1).masked_fill(~mask, float("-inf"))
            s[1] = 0
            w = torch.softmax(s, 1).masked_fill(~mask, 0.0)
            ref = p.proj((w[..., None] * x).sum(1))
        self.assertTrue(torch.allclose(ref, out.detach(), atol=1e-6))
        sb = M.SeqBranch(8, 4)
        with torch.no_grad():
            sb.empty.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))
            o = sb(x, mask)
        self.assertTrue(torch.equal(o[1], sb.empty))
        self.assertTrue(torch.allclose(o[[0, 2]], sb.pool(x, mask)[[0, 2]]))
        tb = M.TokenBranch(16, 16, 4, project=False)                                  # 路径 C：没有投影，入宽 = tok_dim
        em = torch.randn(3, 5, 16)
        with torch.no_grad():
            o, o2 = tb(em, mask), tb(em.masked_fill(~mask[..., None], 100.0), mask)
        self.assertTrue(torch.isfinite(o).all() and torch.equal(o[1], tb.empty))
        self.assertTrue(torch.equal(o2[[0, 2]], o[[0, 2]]))
        tb(em, mask).sum().backward()
        self.assertTrue(all(q.grad is not None and torch.isfinite(q.grad).all() for q in tb.parameters()))


# ====================================================================== loss / 选模 / 调度
class TestLossSelect(ModelBase, unittest.TestCase):

    def test_pairwise_bce(self):
        g = torch.Generator().manual_seed(0)
        sa, sb = torch.randn(16, generator=g), torch.randn(16, generator=g)
        y = torch.tensor([1, 0, 1, 1, 0] * 3 + [1])
        w = torch.rand(16, generator=g) + 0.1

        def ref(logit, yy, ww=None):
            bce = torch.nn.functional.softplus(logit) - yy * logit                  # = BCEWithLogits(logit, yy)
            return bce.mean() if ww is None else (ww * bce).sum() / ww.sum()

        self.assertAlmostEqual(float(M.pairwise_bce(sa, sb, y)), float(ref(sa - sb, y.float())), places=6)
        self.assertAlmostEqual(float(M.pairwise_bce(sa, sb, y, w)), float(ref(sa - sb, y.float(), w)), places=6)
        self.assertAlmostEqual(float(M.pairwise_bce(sa, sb, y, 3 * w)), float(ref(sa - sb, y.float(), w)), places=6)   # 权重整体缩放不变
        self.assertAlmostEqual(float(M.pairwise_bce(sa, sa, y)), math.log(2.0), places=6)                               # logit 全 0 → ln 2
        for lab, want in ((1, -0.5), (0, 0.5)):                             # d/dlogit = sigmoid(logit) − y
            a = torch.zeros(1, requires_grad=True)
            M.pairwise_bce(a, torch.zeros(1), torch.tensor([lab])).backward()
            self.assertEqual(float(a.grad), want)

    def test_best_tracker_select_lr(self):
        tr = M.BestTracker("max")
        seq = [0.55, 0.60, 0.60, float("nan"), 0.59, 0.70]
        self.assertEqual([tr.update(i + 1, v) for i, v in enumerate(seq)], [True, True, False, False, False, True])
        self.assertEqual((tr.best_step, tr.best_val, tr.n_evals), (6, 0.70, 6))        # 严格更优才算；并列不换；NaN 不算
        self.assertEqual(tr.state(), {"best_step": 6, "best_val": 0.7, "n_evals": 6, "mode": "max"})
        tr = M.BestTracker("max")
        self.assertEqual([tr.update(i + 1, v) for i, v in enumerate([0.60, 0.60])], [True, False])
        self.assertEqual(tr.best_step, 1)
        tr = M.BestTracker("max")
        for i, v in enumerate([float("nan"), float("inf"), None, "x"]):
            self.assertFalse(tr.is_better(v))
            tr.update(i + 1, v)
        self.assertEqual((tr.best_step, tr.best_val), (None, None))
        self.assertTrue(tr.update(9, 0.3) and tr.best_step == 9)
        tr = M.BestTracker("min")
        for i, v in enumerate([1.0, 0.9, 0.95]):
            tr.update(i + 1, v)
        self.assertEqual((tr.best_step, tr.best_val), (2, 0.9))
        with self.assertRaises(ValueError):
            M.BestTracker("median")
        recs = [{"step": 1, "inter_auc": 0.5}, {"step": 2, "inter_auc": 0.7}, {"step": 3, "inter_auc": 0.7},
                {"step": 4, "inter_auc": None}]
        self.assertEqual(M.select_step(recs), (2, 0.7))
        self.assertEqual((M.select_step(recs, key="loss", mode="min"), M.select_step([])), ((None, None), (None, None)))
        lf = TV.lr_factor
        self.assertAlmostEqual(lf(0, 100, 5), 0.2, places=12)                          # 5% warmup：线性升
        self.assertAlmostEqual(lf(4, 100, 5), 1.0, places=12)
        xs = [lf(s, 100, 5) for s in range(5, 100)]
        self.assertTrue(all(a >= b for a, b in zip(xs, xs[1:])))                      # 之后 cosine 单调不升
        self.assertLess(xs[-1], 1e-3)
        self.assertAlmostEqual(lf(0, 1, 1), 1.0, places=12)
        # F7: 监控类字段 (log_every, train_eval_pairs, eval_sample_seed) 不进 frozen_hp_md5；
        #     但 eval_every / score_bs / no_tf32 / seeds 会影响结果，必须进 frozen_hp_md5
        h1 = TV.HP(log_every=100, train_eval_pairs=10, eval_sample_seed=0)
        h2 = TV.HP(log_every=3, train_eval_pairs=5, eval_sample_seed=9)
        f1, m1 = h1.frozen()
        m2 = h2.frozen()[1]
        self.assertEqual(m1, m2)
        self.assertEqual(set(f1), {x.name for x in dataclasses.fields(TV.HP)} - set(TV.MONITOR_ONLY))
        self.assertNotEqual(m1, TV.HP(eval_every=7).frozen()[1])
        self.assertNotEqual(m1, TV.HP(score_bs=256).frozen()[1])
        self.assertNotEqual(m1, TV.HP(lr=1e-3).frozen()[1])
        self.assertNotEqual(m1, TV.HP().frozen({"id_fields": ["a"]})[1])
        self.assertNotEqual(m1, TV.HP().frozen({"no_tf32": True})[1])
        self.assertNotEqual(m1, TV.HP().frozen({"seeds": [42, 43]})[1])
        self.assertEqual(TV.HP().frozen({"id_fields": ["a"]})[0]["id_fields"], ["a"])
        self.assertEqual((TV.HP().pair_type, TV.HP().alpha, TV.HP().lr, TV.HP().wd, TV.HP().batch, TV.HP().clip,
                          TV.HP().epochs, TV.HP().warmup, TV.HP().eval_every),
                         ("both", 0.5, 1e-4, 0.1, 128, 5.0, 2.0, 0.05, 200))            # spec §3.4 的默认值

    def test_cli_helpers(self):
        ap = TV.build_parser()
        a = ap.parse_args(["train"])
        self.assertEqual((TV.model_name(a, "both"), TV.id_fields_of(a), list(DS.ID_FIELDS)),
                         ("both", list(DS.ID_FIELDS), list(DS.ID_FIELDS)))
        a.text, a.pair_type, a.tag = "c+b", "inter", "noid"
        self.assertEqual((TV.model_name(a, "img"), TV.model_name(a, "both")), ("img_CB_inter_noid", "both_CB_inter_noid"))
        a.name = "foo"
        self.assertEqual(TV.model_name(a, "both"), "foo_noid")
        self.assertEqual((TV.split_list("a, b c"), TV.split_list(None)), (["a", "b", "c"], []))
        a = ap.parse_args(["train", "--drop-id-fields", "creative_id", "aweme"])
        self.assertEqual(TV.id_fields_of(a), [f for f in DS.ID_FIELDS if f not in ("creative_id", "aweme")])
        with self.assertRaises(SystemExit):
            TV.id_fields_of(ap.parse_args(["train", "--drop-id-fields", "nope"]))
        for argv in (["train", "--lr", "0"], ["train", "--warmup", "1"], ["train", "--epochs", "0"]):
            with self.assertRaises(SystemExit):
                TV.make_hp(ap.parse_args(argv))
        hp = TV.make_hp(ap.parse_args(["train", "--steps", "3", "--epochs", "1.5"]))
        self.assertEqual((hp.steps, hp.epochs), (3, 1.5))
        self.assertEqual(str(TV.pick_device(ap.parse_args(["train", "--device", "cpu", "--allow-cpu"]))), "cpu")
        self.assertEqual((TV.rel(os.path.join(DS.REPO, "a", "b")), TV.rel("/nonexistent/x")), ("a/b", "/nonexistent/x"))
        self.assertEqual((TV.compact_text("A+B"), TV.compact_text("C+B"), TV.compact_text("B")), ("AB", "CB", "B"))
        self.assertEqual(TV.J({"a": np.float32(1.5), "b": float("nan"), "c": [np.int64(3), np.bool_(True)], "d": np.arange(3)}),
                         {"a": 1.5, "b": None, "c": [3, True], "d": [0, 1, 2]})

    def test_score_vector_and_eval_fns(self):
        D, m = self.model("both", "B")
        m.train()
        units = D.val_units.astype(np.int64)
        sc = TV.score_vector(D, m, units, bs=16)
        self.assertEqual((len(sc), sc.dtype), (D.units.n, np.float64))
        self.assertTrue(m.training)                                                   # 打分不改变模型原来的模式
        m.eval()
        TV.score_vector(D, m, units, bs=16)
        self.assertFalse(m.training)
        other = np.setdiff1d(np.arange(D.units.n), units)
        self.assertTrue(np.isnan(sc[other]).all() and np.isfinite(sc[units]).all())
        for bs in (1, 7, 100000):                                                     # 与 batch 怎么切无关（数值意义上）；unit 之外仍是 NaN
            s2 = TV.score_vector(D, m, units, bs=bs)
            self.assertTrue(np.allclose(sc[units], s2[units], atol=1e-5, rtol=0) and np.isnan(s2[other]).all(), bs)
        self.assertTrue(np.isnan(TV.score_vector(D, m, [], bs=16)).all())
        with torch.no_grad():
            one = np.array([float(m.score_units(D.unit_batch(torch.tensor([u])))[0]) for u in units[:6]])
        self.assertTrue(np.allclose(one, sc[units[:6]], atol=1e-5, rtol=0))
        all20 = D.ctr20_idx("train", "both")
        tf = TV.make_train_fn(D, TV.HP(train_eval_pairs=20))
        self.assertEqual((len(tf.pair_idx), set(tf.pair_idx.tolist()) <= set(all20.tolist())), (20, True))
        self.assertTrue(np.array_equal(tf.pair_idx, TV.make_train_fn(D, TV.HP(train_eval_pairs=20)).pair_idx))   # 固定采样
        self.assertTrue(np.array_equal(TV.make_train_fn(D, TV.HP(train_eval_pairs=0)).pair_idx, all20))
        r = tf(m)
        self.assertEqual((r["n_pairs"], r["n_ctr20"]), (20, 20))                     # 只用 is_ctr20=1 的 pair
        self.assertTrue(math.isfinite(r["inter_auc"]) and math.isfinite(r["cross_auc"]))
        rv = TV.make_val_fn(D, 32)(m)
        self.assertTrue(set(TV.METRICS4 + ("overall_auc", "n_pairs", "n_iso_inter", "n_iso_cross")) <= set(rv))
        T = D.pairs["val"]
        sv = TV.score_vector(D, m, D.val_units, 32)
        mk = T.is20 & (T.ptype == DS.INTER)
        self.assertEqual(rv["inter_auc"], DS.pair_auc(T.y[mk] == 1, sv[T.ua[mk]] - sv[T.ub[mk]]))
        self.assertEqual(rv["n_pairs"], len(T))


# ====================================================================== train_one
class TestTrainOne(ModelBase, unittest.TestCase):
    HPK = dict(batch=8, lr=1e-2, wd=0.0, dropout=0.0, steps=7, warmup=0.1, eval_every=3, log_every=2, train_eval_pairs=0)

    def test_train_one_val_selection_scripted(self):
        """val inter-AUC 严格更优才换 ckpt：ckpt 里存的就是最优那一步的权重（不是最后一步）；并列保留更早；全 NaN 才兜底。"""
        D = self.data("both", "A+B")
        hp = TV.HP(**self.HPK)
        script = {3: 0.55, 6: 0.60, 7: 0.59}
        snaps, calls, logs = {}, [], []

        def val_fn(model):
            step = (3, 6, 7)[len(calls) % 3]                   # redo 重训时脚本从头再来
            calls.append(step)
            snaps[step] = {k: v.detach().clone() for k, v in model.state_dict().items()}
            return {"inter_auc": script[step], "cross_auc": script[step] - 0.1, "overall_auc": script[step] - 0.05}

        def train_fn(model):
            return {"n_pairs": 5, "inter_auc": 0.5, "cross_auc": 0.5, "overall_auc": 0.5}

        out = os.path.join(self.tmp, "sel")
        res = TV.train_one(D, 42, out, hp, log=logs.append, val_fn=val_fn, train_fn=train_fn, train_scores=False, score_bs=64)
        self.assertEqual(calls, [3, 6, 7])
        sel = res["select"]
        self.assertEqual((sel["best_step"], sel["best_val_inter_auc"], sel["n_evals"], sel["fallback_final"],
                          sel["metric"], sel["mode"]), (6, 0.60, 3, False, "val_inter_auc", "max"))
        self.assertEqual([(r["step"], r["is_best"], r["best_step"]) for r in read_jsonl(out + "/val_log.jsonl")],
                         [(3, True, 3), (6, True, 6), (7, False, 6)])
        tr = read_jsonl(out + "/train_log.jsonl")
        self.assertEqual([(r["step"], r["kind"]) for r in tr], [(2, "loss"), (3, "auc"), (4, "loss"), (6, "auc"), (7, "auc")])
        self.assertEqual([(r["n_pairs"], r["inter_auc"]) for r in tr if r["kind"] == "auc"], [(5, 0.5)] * 3)   # train_fn 的返回并进了记录
        self.assertEqual([r["step"] for r in tr if r["kind"] == "loss" and "overall_auc" in r], [])           # loss 记录不带 AUC
        self.assertTrue(all(math.isfinite(r["loss"]) and math.isfinite(r["grad_norm"]) and r["lr"] > 0 for r in tr))
        self.assertEqual(sorted(os.listdir(out)), sorted(SEED_FILES))
        self.assertEqual(read_json(out + "/metrics.json"), res)
        ck = load_ck(out + "/ckpt.pt")
        self.assertEqual((ck["step"], ck["seed"], ck["n_steps"], ck["inputs"], ck["text"], ck["model_class"]),
                         (6, 42, 7, "both", "A+B", "CTRRewardModelV5"))
        self.assertEqual((ck["val"]["step"], ck["val"]["inter_auc"], ck["train"]["step"], ck["train"]["kind"]), (6, 0.60, 6, "auc"))
        self.assertEqual((ck["hp"]["steps"], ck["hp"]["eval_every"]), (7, 3))
        self.assertTrue(all(torch.equal(ck["model"][k], v) for k, v in snaps[6].items()))     # = best 那一步的权重
        self.assertFalse(all(torch.equal(ck["model"][k], v) for k, v in snaps[7].items()))    # ≠ 最后一步
        self.assertNotIn("tok_table", ck["model"])
        self.assertEqual({f: dict(v) for f, v in ck["id_vocab"].items()}, {f: dict(v) for f, v in D.vocab.items()})
        self.assertIsNone(ck["tok_remap"])
        text = " ".join(logs)
        for want in ("★best@6", "best@6:", "isq 权重", "存 ckpt 2 次", "评测 3 次"):
            self.assertIn(want, text)
        # 已完成的 seed 默认跳过（不重写 ckpt）；--redo 重训，同 seed 结果可复现
        mt = os.path.getmtime(out + "/ckpt.pt")
        n0 = len(logs)
        res2 = TV.train_one(D, 42, out, hp, log=logs.append, val_fn=val_fn, train_fn=train_fn, train_scores=False)
        self.assertEqual((res2, calls), (res, [3, 6, 7]))
        self.assertTrue(any("skip" in line for line in logs[n0:]))
        self.assertEqual(os.path.getmtime(out + "/ckpt.pt"), mt)
        res3 = TV.train_one(D, 42, out, hp, log=logs.append, val_fn=val_fn, train_fn=train_fn, train_scores=False, redo=True)
        self.assertEqual(calls, [3, 6, 7, 3, 6, 7])
        self.assertEqual({k: v for k, v in res3.items() if k != "secs"}, {k: v for k, v in res.items() if k != "secs"})

        def run(name, vals):
            o = os.path.join(self.tmp, "sel_" + name)
            it, n = iter(vals), [0]

            def vf(model):
                n[0] += 1
                return {"inter_auc": next(it)}

            r = TV.train_one(D, 43, o, hp, log=lambda m: None, val_fn=vf, train_fn=train_fn, train_scores=False, score_bs=64)
            return r, read_jsonl(o + "/val_log.jsonl"), load_ck(o + "/ckpt.pt"), n[0]

        r, va, ck, _ = run("tie", [0.6, 0.6, 0.59])                                   # 并列保留更早的 step
        self.assertEqual((r["select"]["best_step"], ck["step"], [x["is_best"] for x in va]), (3, 3, [True, False, False]))
        r, va, ck, _ = run("late", [0.5, 0.7, 0.7])
        self.assertEqual((r["select"]["best_step"], ck["step"], [x["is_best"] for x in va]), (6, 6, [True, True, False]))
        with self.assertRaisesRegex(RuntimeError, "无法选模"):
            run("nan", [float("nan")] * 4)                                            # F6: 全 NaN 直接失败
        self.assertEqual(read_json(os.path.join(self.tmp, "sel_nan", "done.json"))["status"], "invalid_selection")
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "sel_nan", "ckpt.pt")))

    def test_train_one_scores_alignment(self):
        """scores_*.npz ↔ metrics.json ↔ val_log ↔ ckpt：unit 行号升序去重且恰好覆盖该 split；AUC 从文件重算一致；ckpt 复原逐位复现；
        同一 unit 在 train / val / test 文件里分数相同；harness 读出来的点估计 = metrics.json。"""
        S = self.S
        for text in ("A+B", "B", "C"):
            with self.subTest(text=text):
                D = self.data("both", text)
                out = os.path.join(self.tmp, "align_" + text)
                hp = TV.HP(batch=16, lr=1e-2, wd=0.0, dropout=0.0, steps=6, warmup=0.2, eval_every=3, log_every=3,
                           train_eval_pairs=40)
                logs = []
                res = TV.train_one(
                    D, 42, out, hp, log=logs.append, score_bs=64, train_scores=True,
                    extra={"dropout": 0.0, "data_args": {"id_min_freq": 1, "tok_min_freq": 5, "max_tokens": D.max_tokens,
                                                         "max_n": D.max_n}})
                self.assertEqual(read_json(out + "/metrics.json"), res)
                self.assertEqual(sorted(os.listdir(out)), sorted(SEED_FILES + ["scores_train.npz"]))
                got = {}
                for sp in ("train", "val", "test"):
                    u, s = DS.load_scores(os.path.join(out, f"scores_{sp}.npz"))
                    units = getattr(D, sp + "_units")
                    self.assertTrue(np.array_equal(u, units))                        # 行号升序去重 = 该 split 的全部 unit
                    self.assertEqual((s.dtype, s.shape), (np.float32, units.shape))
                    self.assertTrue(np.isfinite(s).all())
                    got[sp] = (u, s)
                    for k, v in res[sp]["from_file"].items():
                        self.assertEqual(v, res[sp][k])
                for a, b in (("train", "val"), ("train", "test"), ("val", "test")):   # 重叠 unit 在各文件里逐位相同
                    cm = np.intersect1d(got[a][0], got[b][0])
                    self.assertTrue(np.array_equal(got[a][1][np.isin(got[a][0], cm)], got[b][1][np.isin(got[b][0], cm)]))
                for sp in ("val", "test"):
                    T = D.pairs[sp]
                    sc = np.full(D.units.n, np.nan)
                    sc[got[sp][0]] = got[sp][1]
                    again = DS.metric_aucs(T, np.arange(len(T)), sc, D.train_urls)
                    for k in TV.METRICS4 + ("overall_auc",):
                        self.assertEqual(again[k], res[sp][k])
                va = read_jsonl(out + "/val_log.jsonl")
                self.assertEqual([r["step"] for r in va], [3, 6])
                best = res["select"]["best_step"]
                rec = [r for r in va if r["step"] == best][0]
                self.assertEqual((rec["is_best"], rec["inter_auc"], sum(r["is_best"] for r in va)),
                                 (True, res["select"]["best_val_inter_auc"], 1 if best == 3 else 2))
                self.assertAlmostEqual(res["val"]["inter_auc"], res["select"]["best_val_inter_auc"], delta=1e-6)
                self.assertEqual(res["select"]["val_inter_auc_from_file"], res["val"]["inter_auc"])
                self.assertFalse(any("警告" in line for line in logs))
                m2, ck = M.load_ckpt(os.path.join(out, "ckpt.pt"), tok_table=D.tok_table)
                self.assertFalse(m2.training)
                self.assertEqual(ck["step"], best)
                again = TV.score_splits(D, m2, 64, ["train", "val", "test"])
                for sp in ("train", "val", "test"):
                    self.assertTrue(np.array_equal(again[sp][1], got[sp][1]), sp)     # 同 batch size：逐位复现
                    self.assertTrue(np.array_equal(again[sp][0], got[sp][0]))
                self.assertTrue(np.allclose(TV.score_splits(D, m2, 7, ["val"])["val"][1], got["val"][1], atol=1e-5, rtol=0))
                with torch.no_grad():
                    for i, u in enumerate(D.val_units[:5].tolist()):
                        self.assertAlmostEqual(float(m2.score_units(D.unit_batch(torch.tensor([u])))[0]),
                                               float(got["val"][1][i]), delta=1e-5)
                self.assertEqual(res["n_params_trainable"], self.model("both", text)[1].n_params)
                TV.check_vocab(D, ck, logs.append)                                    # 词表一致：不抛
                self.assertEqual({f: dict(v) for f, v in ck["id_vocab"].items()}, {f: dict(v) for f, v in D.vocab.items()})
                if text == "C":
                    self.assertTrue(np.array_equal(ck["tok_remap"].numpy(), D.tok_remap))
                else:
                    self.assertIsNone(ck["tok_remap"])
                # harness 按 score 文件所在目录名（seed<k>）认 seed：按 run_arm 的布局放进 seed42/ 再调
                hz = os.path.join(self.tmp, "hz_" + text, "seed42")
                os.makedirs(hz, exist_ok=True)
                for sp in ("train", "val", "test"):
                    shutil.copyfile(os.path.join(out, f"scores_{sp}.npz"), os.path.join(hz, f"scores_{sp}.npz"))
                hres = H.evaluate(S["split_dir"], [os.path.join(hz, f"scores_{sp}.npz") for sp in ("train", "val", "test")],
                                  B=0, seed=0, quiet=True)
                self.assertEqual(hres["meta"]["seeds"], [42])
                for sp, k in [("train", "inter_auc"), ("train", "cross_auc")] + [(sp, k) for sp in ("val", "test") for k in TV.METRICS4]:
                    self.assertAlmostEqual(hres["metrics"][sp][k]["per_seed"]["42"]["point"], res[sp][k], delta=1e-9, msg=(sp, k))
                    n_all = res[sp]["n_ctr20_" + ("inter" if "inter" in k else "cross")]
                    if k in ("inter_auc", "cross_auc"):           # iso_* 是「url 不在 train_urls」的子集，只保证是子集
                        self.assertEqual(hres["metrics"][sp][k]["n_pairs"], n_all, msg=(sp, k))
                    else:
                        self.assertLessEqual(hres["metrics"][sp][k]["n_pairs"], n_all, msg=(sp, k))
                dn = read_json(os.path.join(out, "done.json"))
                self.assertEqual((dn["status"], dn["seed"], dn["best_step"], res["steps"]), ("done", 42, best, 6))


# ====================================================================== CLI / harness
class TestCli(ModelBase, unittest.TestCase):

    def feat_args(self, **over):
        """把全部特征路径指到合成目录（默认路径是真实数据的，单测不能碰）。"""
        P = SY.synth_paths(self.S)
        flag = {"vision": "--vision-npz", "plan": "--plan-npz", "ocr": "--ocr-npz", "title": "--title-npz",
                "tokens": "--tokens-npz", "plan_dir": "--plan-dir", "ocr_lines": "--ocr-lines"}
        args = ["--data-dir", self.S["data_dir"], "--split-dir", self.S["split_dir"], "--qwen-dir", self.S["qwen_dir"],
                "--workers", "2", "--device", "cpu", "--allow-cpu", "--threads", "4"]
        for k, f in flag.items():
            args += [f, over.get(k, P[k])]
        return args

    @staticmethod
    def train_args(**over):
        """一份很小的训练配置（2 步）；值给 None 表示去掉这个参数（用默认值）。"""
        # 合成特征是 16 维（不是 768 / 1152）：底座用 auto（跟随 npz 宽度）+ 旧 pool 读出，
        # 让 CLI 端到端测到「改动前」的行为；新默认 siglip384+dual 由 TestVisionMainline 覆盖。
        # 文本底座同理用 auto（合成 plan 8 / OCR 12 / title 10 维，不是 512/768/1152）。
        v = {"--steps": "2", "--eval-every": "1", "--log-every": "1", "--seeds": "42", "--eval-B": "20", "--batch": "16",
             "--train-eval-pairs": "60", "--score-bs": "64", "--lr": "1e-2", "--wd": "0", "--dropout": "0",
             "--vision-encoder": "auto", "--vision-mode": "pool", "--text-encoder": "auto"}
        v.update(over)
        out = []
        for k, x in v.items():
            if x is not None:
                out += [k] + (x if isinstance(x, list) else [x])
        return out

    def run_cli(self, argv):
        """跑 TV.main，返回 stdout（stderr 丢弃：失败臂的 traceback 走 stderr）。"""
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            TV.main(argv)
        return buf.getvalue()

    def test_device_no_cpu_fallback(self):
        """owner 硬规则：训练入口禁止静默回落 CPU。

        - 无 CUDA 时 `--device auto` / `--device cuda` 必须报错（不能悄悄跑 CPU）；
        - `--device cpu` 必须同时给 `--allow-cpu`，否则报错；
        - 给了 `--allow-cpu` 才返回 cpu，并打印 `[WARN] 使用 CPU 训练`；
        - 默认 --device 是 cuda（不是 auto/cpu）。
        """
        ap = TV.build_parser()
        self.assertEqual(ap.parse_args(["train"]).device, "cuda")
        self.assertFalse(ap.parse_args(["train"]).allow_cpu)
        with unittest.mock.patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "--device auto 需要 CUDA"):
                TV.pick_device(ap.parse_args(["train", "--device", "auto"]))
            with self.assertRaisesRegex(RuntimeError, "--device cuda 需要 CUDA"):
                TV.pick_device(ap.parse_args(["train", "--device", "cuda"]))
            with self.assertRaisesRegex(RuntimeError, "--allow-cpu"):
                TV.pick_device(ap.parse_args(["train", "--device", "cpu"]))
            self.assertEqual(str(TV.pick_device(ap.parse_args(["train", "--device", "cpu", "--allow-cpu"]))), "cpu")
        with unittest.mock.patch.object(torch.cuda, "is_available", return_value=True):
            self.assertEqual(str(TV.pick_device(ap.parse_args(["train", "--device", "auto"]))), "cuda")
            self.assertEqual(str(TV.pick_device(ap.parse_args(["train"]))), "cuda")

    def test_cli_three_arms_end_to_end(self):
        """一份 --out 里顺序训 img / plan / both：冻结超参与步数三臂一致；每臂各有自己的 val 选模、scores、harness 结果；
        已完成的 seed 跳过；score 子命令逐位复现；noid / inter 消融进得了同一个汇总；一个臂失败不拖累其余臂。"""
        J = os.path.join
        S = self.S
        out = J(self.tmp, "run")
        self.run_cli(["train", "--inputs", "img", "plan", "both", "--out", out] + self.feat_args() + self.train_args())
        root = read_json(J(out, "settings.json"))
        self.assertEqual((sorted(root["arms"]), root["arms_failed"], len(root["invocations"])), (["both", "img", "plan"], [], 1))
        self.assertEqual(read_json(J(out, "done.json"))["status"], "done")
        self.assertEqual(sorted(os.listdir(out)),
                         sorted(["arms_summary.json", "arms_summary.md", "done.json", "run.log", "settings.json", "both", "img", "plan"]))
        self.assertIn("train_v5 →", read_text(J(out, "run.log")))
        arms = root["arms"]
        self.assertEqual(len({x["frozen_hp_md5"] for x in arms.values()}), 1)         # 三臂冻结超参（含步数）一致
        self.assertEqual({x["steps"] for x in arms.values()}, {2})
        self.assertEqual(len({json.dumps(read_json(J(out, k, "settings.json"))["frozen_hp"], sort_keys=True) for k in arms}), 1)
        sc = {}
        for arm in ("img", "plan", "both"):
            md = J(out, arm)
            self.assertEqual(sorted(os.listdir(md)), ["eval_v5.json", "eval_v5_report.md", "seed42", "settings.json", "train.log"])
            self.assertEqual(sorted(os.listdir(J(md, "seed42"))), sorted(SEED_FILES + ["scores_train.npz"]))
            st = read_json(J(md, "settings.json"))
            self.assertEqual((st["inputs"], st["seeds"], st["seeds_done"], st["harness"], st["frozen_hp_md5"], st["pair_type"]),
                             (arm, [42], [42], "ok", arms[arm]["frozen_hp_md5"], "both"))
            self.assertEqual((st["hp"]["lr"], st["hp"]["wd"], st["hp"]["batch"], st["hp"]["steps"], st["hp"]["dropout"]),
                             (1e-2, 0.0, 16, 2, 0.0))
            self.assertEqual(st["structure"]["summary"]["n_params_trainable"], arms[arm]["n_params_trainable"])
            self.assertIn("==== %s 完成" % arm, read_text(J(md, "train.log")))
            mt = read_json(J(md, "seed42", "metrics.json"))
            self.assertEqual((mt["harness"]["status"], mt["harness"]["cross_check"], mt["harness"]["B"], mt["harness"]["cluster"]),
                             ("ok", "ok", 20, "dyadic"))
            for sp in ("val", "test"):
                self.assertTrue(set(k for k in TV.METRICS4 if mt[sp][k] is not None) <= set(mt["harness"][sp]))
                for k in TV.METRICS4:
                    if mt[sp][k] is not None:
                        self.assertAlmostEqual(mt["harness"][sp][k]["point"], mt[sp][k], delta=1e-9, msg=(arm, sp, k))
            self.assertEqual((mt["inputs"], mt["text"], mt["steps"], mt["select"]["n_evals"], mt["seed"]), (arm, "A+B", 2, 2, 42))
            self.assertIn(mt["select"]["best_step"], (1, 2))
            self.assertEqual([r["step"] for r in read_jsonl(J(md, "seed42", "val_log.jsonl"))], [1, 2])
            self.assertEqual([r["step"] for r in read_jsonl(J(md, "seed42", "train_log.jsonl"))], [1, 2])
            ev = read_json(J(md, "eval_v5.json"))
            self.assertEqual((ev["meta"]["seeds"], ev["meta"]["B"], ev["meta"]["cluster"]), ([42], 20, "dyadic"))
            self.assertIsNotNone(ev["metrics"]["test"]["iso_cross_auc"]["ci95"])
            self.assertIn("## test", read_text(J(md, "eval_v5_report.md")))
            sc[arm] = {sp: DS.load_scores(J(md, "seed42", f"scores_{sp}.npz")) for sp in ("train", "val", "test")}
        need = {arm: sorted(k for k, v in read_json(J(out, arm, "settings.json"))["need"].items() if v) for arm in arms}
        self.assertEqual(need["img"], ["title", "vision"])                           # img 臂不装 plan / OCR / token
        self.assertEqual(need["plan"], ["plan_sent", "plan_tok"])
        self.assertEqual(need["both"], ["plan_sent", "plan_tok", "title", "vision"])   # 默认 --ocr off：both = img+plan
        self.assertEqual(read_json(J(out, "img", "settings.json"))["data"]["tok_table"], {})
        self.assertEqual(read_json(J(out, "plan", "settings.json"))["data"]["tok_table"]["shape"], [SY.V_ROWS, SY.V_DIM])
        n = {a: arms[a]["n_params_trainable"] for a in arms}
        self.assertGreater(n["both"], max(n["img"], n["plan"]))
        for a, b in (("img", "plan"), ("img", "both"), ("plan", "both")):             # 三个臂确实是三个不同的模型
            self.assertFalse(np.array_equal(sc[a]["val"][1], sc[b]["val"][1]), (a, b))
        summ = read_json(J(out, "arms_summary.json"))
        self.assertEqual(sorted(summ), ["both", "img", "plan"])
        self.assertEqual(summ["both"]["seeds"]["42"], read_json(J(out, "both", "seed42", "metrics.json")))
        md = read_text(J(out, "arms_summary.md"))
        self.assertIn("三臂一致", md)
        self.assertEqual(sum(line.startswith("| ") for line in md.splitlines()), 4)    # 表头 + 三臂（分隔行是 |---）

        # ---- 再跑一次（相同 --seeds 42）：已完成的 seed 42 跳过、ckpt 不动
        mt0 = {arm: os.path.getmtime(J(out, arm, "seed42", "ckpt.pt")) for arm in arms}
        so0 = self.run_cli(["train", "--inputs", "img", "both", "--out", out] + self.feat_args() + self.train_args())
        self.assertEqual(so0.count("skip "), 2)
        for arm in ("img", "both"):
            self.assertEqual(os.path.getmtime(J(out, arm, "seed42", "ckpt.pt")), mt0[arm])
        # ---- 再跑一次（多给一个 seed 43）：seeds 列表变化 → 校验重训，harness 汇总两个 seed
        self.run_cli(["train", "--inputs", "img", "both", "--out", out] + self.feat_args()
                     + self.train_args(**{"--seeds": ["42", "43"]}))
        for arm in ("img", "both"):
            m43 = read_json(J(out, arm, "seed43", "metrics.json"))
            self.assertEqual((m43["seed"], m43["harness"]["status"], m43["harness"]["cross_check"]), (43, "ok", "ok"))
            self.assertEqual(read_json(J(out, arm, "eval_v5.json"))["meta"]["seeds"], [42, 43])
            self.assertEqual(read_json(J(out, arm, "settings.json"))["seeds_done"], [42, 43])
            arms_s = read_json(J(out, "settings.json"))["arms"][arm]["seeds"]     # JSON 里 key 是字符串
            self.assertEqual(sorted(int(s) for s in arms_s), [42, 43])
            self.assertEqual([arms_s[s]["best_step"] for s in sorted(arms_s)],
                             [read_json(J(out, arm, f"seed{s}", "metrics.json"))["select"]["best_step"] for s in ("42", "43")])
        root = read_json(J(out, "settings.json"))
        self.assertEqual((len(root["invocations"]), root["arms_failed"], read_json(J(out, "done.json"))["status"]), (3, [], "done"))

        # ---- score 子命令：与训练时落盘的分数逐位相同
        new = J(self.tmp, "rescore")
        self.run_cli(["score", "--ckpt", J(out, "both", "seed42", "ckpt.pt"), "--split", "val", "test", "train", "--score-bs", "64",
                      "--out-dir", new] + self.feat_args())
        for sp in ("train", "val", "test"):
            u0, s0 = sc["both"][sp]
            u1, s1 = DS.load_scores(J(new, f"scores_{sp}.npz"))
            self.assertTrue(np.array_equal(u0, u1) and np.array_equal(s0, s1), sp)
        Dc = self.data("both", "C")
        cdir = J(self.tmp, "cmodel")
        TV.train_one(Dc, 42, cdir, TV.HP(batch=16, lr=1e-2, wd=0.0, steps=1, eval_every=1, log_every=1, train_eval_pairs=10),
                     log=lambda m: None, score_bs=64, train_scores=False,
                     extra={"data_args": {"id_min_freq": 1, "tok_min_freq": 5, "max_tokens": Dc.max_tokens, "max_n": Dc.max_n}})
        self.run_cli(["score", "--ckpt", J(cdir, "ckpt.pt"), "--split", "val", "test", "--score-bs", "64", "--out-dir", new,
                      "--tok-min-freq", "1"] + self.feat_args())                     # ckpt 里存的词表参数优先于 CLI
        for sp in ("val", "test"):
            u0, s0 = DS.load_scores(J(cdir, f"scores_{sp}.npz"))
            u1, s1 = DS.load_scores(J(new, f"scores_{sp}.npz"))
            self.assertTrue(np.array_equal(u0, u1) and np.array_equal(s0, s1), sp)
        ck = load_ck(J(out, "both", "seed42", "ckpt.pt"))
        v = ck["id_vocab"]["country"]
        k0, k1 = sorted(v)[:2]
        v[k0], v[k1] = v[k1], v[k0]                                                   # 词表对调两行 → 下标语义变了
        torch.save(ck, J(self.tmp, "bad_id.pt"))
        with self.assertRaisesRegex(ValueError, "id 词表"):
            self.run_cli(["score", "--ckpt", J(self.tmp, "bad_id.pt"), "--split", "val"] + self.feat_args())
        ck = load_ck(J(cdir, "ckpt.pt"))
        ck["tok_remap"] = ck["tok_remap"] + 1
        torch.save(ck, J(self.tmp, "bad_tok.pt"))
        with self.assertRaisesRegex(ValueError, "token 重映射表"):
            self.run_cli(["score", "--ckpt", J(self.tmp, "bad_tok.pt"), "--split", "val"] + self.feat_args())

        # ---- 消融跑进同一份 --out：少两个字段 → 参数更少、冻结超参的哈希不同，汇总表点出「不一致」
        self.run_cli(["train", "--inputs", "both", "--drop-id-fields", "creative_id", "aweme", "--tag", "noid", "--out", out]
                     + self.feat_args() + self.train_args())
        md = J(out, "both_noid")
        st = read_json(J(md, "settings.json"))
        noid = read_json(J(out, "settings.json"))["arms"]["both_noid"]
        self.assertEqual((st["args"]["drop_id_fields"], st["seeds_done"], noid["harness"]), (["creative_id", "aweme"], [42], "ok"))
        self.assertNotIn("creative_id", load_ck(J(md, "seed42", "ckpt.pt"))["config"]["id_fields"])
        self.assertLess(noid["n_params_trainable"], n["both"])
        self.assertNotEqual(noid["frozen_hp_md5"], arms["both"]["frozen_hp_md5"])
        root = read_json(J(out, "settings.json"))
        self.assertEqual((len(root["invocations"]), root["arms_failed"], sorted(root["arms"])),
                         (4, [], ["both", "both_noid", "img", "plan"]))
        self.assertEqual(sorted(k for k in read_json(J(out, "arms_summary.json")) if k != "excluded"),
                         ["both", "both_noid", "img", "plan"])
        self.assertIn("**不一致**", read_text(J(out, "arms_summary.md")))

        # ---- 只训 inter pair：步数按 epochs 自动算；val 的 cross / iso 照样监控；harness 关掉时 metrics 里如实记
        out2 = J(self.tmp, "run_inter")
        self.run_cli(["train", "--inputs", "plan", "--out", out2, "--pair-type", "inter", "--no-train-scores", "--eval-harness", "off"]
                     + self.feat_args() + self.train_args(**{"--steps": None, "--eval-every": "2", "--log-every": "2"}))
        D0 = self.data("plan", "B")
        n_steps = DS.plan_steps(D0.pairs["train"], D0.ctr20_idx("train", "both"), "inter", 16, 2.0)
        md = J(out2, "plan_inter")
        mt = read_json(J(md, "seed42", "metrics.json"))
        self.assertEqual((mt["pair_type"], mt["steps"], mt["harness"]["status"], mt["harness"]["has_ci"]),
                         ("inter", n_steps, "off", False))
        self.assertEqual(read_json(J(md, "settings.json"))["hp"]["steps"], n_steps)
        self.assertTrue(math.isfinite(mt["val"]["cross_auc"]) and math.isfinite(mt["val"]["iso_inter_auc"]))
        self.assertEqual(sorted(os.listdir(md)), ["seed42", "settings.json", "train.log"])
        self.assertEqual(sorted(os.listdir(J(md, "seed42"))), sorted(SEED_FILES))
        log_steps = sorted(set(range(2, n_steps + 1, 2)) | {n_steps})
        self.assertEqual([r["step"] for r in read_jsonl(J(md, "seed42", "val_log.jsonl"))], log_steps)
        self.assertEqual([r["step"] for r in read_jsonl(J(md, "seed42", "train_log.jsonl"))], log_steps)

        # ---- 一个臂失败（both 要的 plan 文件不存在）不拖累其余臂；补上文件重跑即接上
        out3 = J(self.tmp, "run_fail")
        with self.assertRaises(SystemExit) as cm:
            self.run_cli(["train", "--inputs", "img", "both", "--out", out3]
                         + self.feat_args(plan=J(self.tmp, "no_such_plan.npz")) + self.train_args())
        self.assertIn("['both']", str(cm.exception))
        root = read_json(J(out3, "settings.json"))
        self.assertEqual((sorted(root["arms"]), root["arms_failed"]), (["img"], ["both"]))
        dn = read_json(J(out3, "done.json"))
        self.assertEqual((dn["status"], dn["arms"], dn["arms_failed"]), ("partial", ["img"], ["both"]))
        self.assertIn("both（inputs=both）失败", read_text(J(out3, "run.log")))
        self.assertTrue(os.path.isfile(J(out3, "img", "seed42", "done.json")))
        self.run_cli(["train", "--inputs", "img", "both", "--out", out3] + self.feat_args() + self.train_args())
        root = read_json(J(out3, "settings.json"))
        self.assertEqual((sorted(root["arms"]), root["arms_failed"], len(root["invocations"])), (["both", "img"], [], 2))
        self.assertEqual(read_json(J(out3, "done.json"))["status"], "done")
        self.assertEqual({k: (v["inputs"], v["model_dir"]) for k, v in root["arms"].items()},   # repo 外的路径 rel() 原样给
                         {"img": ("img", J(out3, "img")), "both": ("both", J(out3, "both"))})

        # ---- 同一个臂的消融（--tag）跑进同一份 --out：根 arms 里各占一项，失败也按模型名记
        out4 = J(self.tmp, "run_tag")
        with self.assertRaises(SystemExit) as cm:
            self.run_cli(["train", "--inputs", "plan", "--tag", "x", "--out", out4, "--eval-harness", "off"]
                         + self.feat_args(plan=J(self.tmp, "no_such_plan.npz")) + self.train_args())
        self.assertIn("['plan_x']", str(cm.exception))
        so = self.run_cli(["train", "--inputs", "plan", "--out", out4, "--eval-harness", "off"] + self.feat_args() + self.train_args())
        self.assertIn("本次完成 ['plan']，失败 []", so)                                  # 退出码只看这次点名的模型
        self.assertIn("之前失败的 ['plan_x']", so)
        root = read_json(J(out4, "settings.json"))
        self.assertEqual((sorted(root["arms"]), root["arms_failed"]), (["plan"], ["plan_x"]))   # plan 成功不被 plan_x 的失败带累
        self.assertEqual(read_json(J(out4, "done.json"))["status"], "partial")                   # 但整份 run 仍算 partial
        with self.assertRaises(SystemExit) as cm2:
            self.run_cli(["train", "--inputs", "plan", "--out", out4, "--eval-harness", "off", "--name", "both"]
                         + self.feat_args() + self.train_args())
        self.assertIn("重名", str(cm2.exception))
        self.assertFalse(os.path.exists(J(out4, "both")))

        # ---- 参数校验：在建目录之前就拦下
        bad = J(TV.OUT_ROOT, "v5test_bad_name")
        self.assertFalse(os.path.exists(bad))
        for argv in (["train", "--out", bad], ["train", "--inputs", "img", "plan", "--name", "x"], ["train", "--text", "X"],
                     ["train", "--eval-every", "0"], ["train", "--drop-id-fields", "nope"], ["train", "--name", "../x"],
                     ["train", "--inputs", "plan", "--name", "both"]):
            with self.assertRaises(SystemExit, msg=argv):
                self.run_cli(argv)
        self.assertFalse(os.path.exists(bad))

    def test_run_harness_modes(self):
        """harness 同进程 / 子进程两种调法结果相同；关闭、没有分数文件、调用失败三种情况如实返回并记进 metrics.json；
        harness 的点估计与自算逐项对账。"""
        J = os.path.join
        D = self.data("both", "B")
        files, own = [], {}
        for seed in (42, 43):
            torch.manual_seed(seed)
            m = M.CTRRewardModelV5(D.cfg)
            for sp, (units, s) in TV.score_splits(D, m, 64, ["val", "test"]).items():
                files.append(DS.save_scores(J(self.tmp, "hz", f"seed{seed}", f"scores_{sp}.npz"), units, s))
                sc = np.full(D.units.n, np.nan)
                sc[units] = s
                own[seed, sp] = DS.metric_aucs(D.pairs[sp], np.arange(len(D.pairs[sp])), sc, D.train_urls)

        def args(mode):
            return TV.build_parser().parse_args(["train", "--eval-harness", mode, "--eval-B", "30", "--eval-seed", "1",
                                                 "--eval-cluster", "url_a"])

        logs = []
        res, status = TV.run_harness(self.S["split_dir"], files, args("import"), J(self.tmp, "h1"), logs.append)
        self.assertEqual(status, "ok")
        self.assertEqual((res["meta"]["seeds"], res["meta"]["B"], res["meta"]["bootstrap_seed"], res["meta"]["cluster"]),
                         ([42, 43], 30, 1, "url_a"))
        for (seed, sp), v in own.items():
            for k in TV.METRICS4:
                self.assertAlmostEqual(res["metrics"][sp][k]["per_seed"][str(seed)]["point"], v[k], delta=1e-9, msg=(seed, sp, k))
        self.assertEqual(read_json(J(self.tmp, "h1", "eval_v5.json"))["metrics"], res["metrics"])
        self.assertIn("## test", read_text(J(self.tmp, "h1", "eval_v5_report.md")))
        logs.clear()
        res2, status2 = TV.run_harness(self.S["split_dir"], files, args("subprocess"), J(self.tmp, "h2"), logs.append)
        self.assertEqual((status2, res2["metrics"]), ("ok", res["metrics"]))
        self.assertTrue(any(line.startswith("[harness] ") for line in logs))
        self.assertIn("## test", read_text(J(self.tmp, "h2", "eval_v5_report.md")))
        met = {"val": dict(own[42, "val"]), "test": dict(own[42, "test"])}
        TV.attach_harness(res, "ok", 42, met, logs.append)
        self.assertEqual((met["harness"]["status"], met["harness"]["cross_check"], met["harness"]["B"], met["harness"]["cluster"]),
                         ("ok", "ok", 30, "url_a"))
        self.assertEqual(met["harness"]["test"]["inter_auc"]["n_pairs"], own[42, "test"]["n_ctr20_inter"])
        self.assertTrue(all(met["harness"]["test"][k]["ci95"][0] <= met["harness"]["test"][k]["ci95"][1] for k in TV.METRICS4))
        self.assertFalse(any("不一致" in line for line in logs))
        met["test"]["inter_auc"] += 0.01
        TV.attach_harness(res, "ok", 42, met, logs.append)
        self.assertEqual(len(met["harness"]["cross_check"]["mismatch"]), 1)
        self.assertTrue(any("不一致" in line for line in logs))
        met = {"val": {"inter_auc": 0.5}}
        with self.assertRaisesRegex(ValueError, "缺少 seed=99"):
            TV.attach_harness(res, "ok", 99, met, logs.append)                           # F2: 没有这个 seed 必须报错
        for mode, files_ in (("off", files), ("import", [])):
            r, s = TV.run_harness(self.S["split_dir"], files_, args(mode), J(self.tmp, "h3"), logs.append)
            self.assertEqual((r, s), (None, "off" if mode == "off" else "没有分数文件"))
        for mode in ("import", "subprocess"):
            logs.clear()
            r, s = TV.run_harness(J(self.tmp, "no_such_split"), files, args(mode), J(self.tmp, "h4"), logs.append)
            self.assertIsNone(r)
            self.assertTrue(s.startswith("failed: "), s)
            self.assertTrue(any("调用失败" in line for line in logs))
            met = {"val": {"inter_auc": 0.5}}
            TV.attach_harness(None, s, 42, met, logs.append)
            self.assertEqual(met["harness"], {"status": s})
            self.assertFalse(os.path.exists(J(self.tmp, "h4", "eval_v5.json")))

    def test_cmd_struct_and_prepare(self):
        """struct：三臂 × 文本开关的结构表与实例化前的 structure_table 逐项一致；缺 Qwen 权重 / token 缓存时如实提示。
        prepare：已存在的缓存不重建；--force 重建出来的内容与原缓存相同。"""
        J = os.path.join
        S = self.S
        jp = J(self.tmp, "struct.json")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            TV.main(["struct", "--data-dir", S["data_dir"], "--split-dir", S["split_dir"], "--qwen-dir", S["qwen_dir"],
                     "--tokens-npz", S["tokens"], "--workers", "2", "--dropout", "0.1", "--json", jp])
        out = read_json(jp)
        D0 = self.data("both", "B")
        self.assertEqual(sorted(out["configs"]), sorted(f"{i}|{t}" for i, t in COMBOS))
        self.assertEqual((out["id_cards"], out["id_dims"]), (D0.cards, D0.dims))
        self.assertEqual(out["frozen_table"], [SY.V_ROWS, SY.V_DIM])
        # struct 不读特征文件（features=False）→ 文本 / 图像分支按 cfg 的缺省入宽算（= 定案视觉 1152 + 真实文本 512 / 768 / 768）；
        # token 入宽 / 词表取自 token 缓存与 Qwen 表（合成的是 1100×32）。期望值按同样的来源构造
        DC = self.data("both", "C")
        base = dataclasses.replace(self.data("both", "A+B").cfg, tok_vocab=DC.cfg.tok_vocab,
                                   vision_dim=1152, vision_encoder="siglip384", vision_mode="dual",
                                   plan_dim=512, ocr_dim=768, title_dim=768)
        self.assertEqual((out["tok_vocab"], DC.cfg.tok_vocab > 0), (DC.cfg.tok_vocab, True))
        for inputs, text in COMBOS:
            self.assertEqual(out["configs"][f"{inputs}|{text}"]["summary"],
                             DS.structure_table(dataclasses.replace(base, inputs=inputs, text=text, dropout=0.1))[1], (inputs, text))
        cfg_s = {k: v["summary"] for k, v in out["configs"].items()}
        self.assertEqual(cfg_s["both|A+B"]["fused_dim"], 768)                         # 默认 --ocr off：both = img+plan
        self.assertGreater(cfg_s["both|A+B"]["n_params_trainable"], max(cfg_s["both|A"]["n_params_trainable"],
                                                                       cfg_s["both|B"]["n_params_trainable"]))
        txt = buf.getvalue()
        self.assertIn("inputs=both text=A+B", txt)
        self.assertIn("| id_emb | campaign_id |", txt)
        self.assertNotIn("※", txt)
        nope = J(self.tmp, "nope")

        def struct(extra):
            p = J(self.tmp, "struct_%d.json" % len(extra))
            b = io.StringIO()
            with contextlib.redirect_stdout(b):
                TV.main(["struct", "--inputs", "both", "--data-dir", S["data_dir"], "--split-dir", S["split_dir"], "--workers", "2",
                         "--json", p] + extra)
            return b.getvalue(), read_json(p)

        txt, o1 = struct(["--qwen-dir", nope, "--tokens-npz", S["tokens"]])           # 没有 Qwen 权重：路径 A 的规模按未知算
        self.assertEqual((txt.count("※"), o1["frozen_table"], o1["tok_vocab"] > 0), (1, None, True))
        self.assertIn("路径 A 的 frozen table", txt)
        self.assertEqual(o1["configs"]["both|A+B"]["summary"]["n_frozen_values"], 0)
        self.assertEqual(o1["configs"]["both|C"]["summary"]["n_params_tok_emb"],
                         out["configs"]["both|C"]["summary"]["n_params_tok_emb"])
        txt, o2 = struct(["--qwen-dir", S["qwen_dir"], "--tokens-npz", J(nope, "x.npz")])  # 没有 token 缓存：A / C 都读不到
        self.assertEqual((txt.count("※"), o2["frozen_table"], o2["tok_vocab"]), (2, None, 0))
        self.assertEqual(o2["configs"]["both|A+B"]["summary"]["n_frozen_values"], 0)
        self.assertEqual(o2["configs"]["both|C"]["summary"]["n_params_tok_emb"], 256)

        ap = TV.build_parser()
        pre = ["prepare", "--data-dir", S["data_dir"], "--plan-dir", S["plan_dir"], "--ocr-lines", S["ocr_lines"], "--workers", "2"]
        b = io.StringIO()
        with contextlib.redirect_stdout(b):
            TV.cmd_prepare(ap.parse_args(pre + ["--out", S["tokens"]]), tok=SY.FakeTokenizer())
        self.assertIn("已存在", b.getvalue())
        new = J(self.tmp, "tok2", "qwen3vl_tokens.npz")
        with contextlib.redirect_stdout(io.StringIO()):
            TV.cmd_prepare(ap.parse_args(pre + ["--out", new, "--qwen-dir", S["qwen_dir"], "--force"]), tok=SY.FakeTokenizer())
        c0, c1 = DS.load_token_cache(S["tokens"]), DS.load_token_cache(new)
        self.assertEqual(sorted(c0), sorted(c1))
        for k in ("aweme", "plan_ids", "plan_len", "ocr_ids", "ocr_len"):
            self.assertTrue(np.array_equal(c0[k], c1[k]) and c0[k].dtype == c1[k].dtype, k)
        self.assertTrue(os.path.isfile(new + ".meta.json"))
        self.assertEqual(DS.default_paths(S["data_dir"])["tokens"],
                         J(S["data_dir"], "feature", "20261208_ctr_v5_text_tokens", "qwen3vl_tokens.npz"))


# ====================================================================== 视觉底座 / 读出结构（图像侧定案合入主线）
class TestVisionMainline(ModelBase, unittest.TestCase):
    """`siglip384 + dual` 合入主线的契约：新默认、结构表对账、全 mask 安全、n_img 双入口、
    以及 `clipL14 + pool` 的逐位回退 / 旧 ckpt 兼容。

    合成特征是 16 维小数据（见 `v5_synth.py`），所以这里只切读出结构（pool/dual），
    真实 768 / 1152 两个宽度的参数量在同一套纯算术里对账（不读真实特征）。
    """

    def _cfg(self, mode="dual", enc="siglip384", dim=None):
        D = self.data("both", "A+B")
        return D, dataclasses.replace(D.cfg, vision_mode=mode, vision_encoder=enc,
                                      vision_dim=(D.cfg.vision_dim if dim is None else dim))

    # ---- 默认值 / 路径 / 结构表
    def test_defaults_paths_and_structure(self):
        c = DS.V5Config()
        self.assertEqual((c.vision_encoder, c.vision_mode, c.vision_dim), ("siglip384", "dual", 1152))
        self.assertEqual(DS.V5Config(vision_encoder="clipL14").vision_dim, 768)
        self.assertEqual(DS.V5Config(vision_encoder="siglip384").vision_dim, 1152)
        self.assertTrue(DS.default_paths("/X")["vision"].endswith(
            "feature/20261211_img_siglip384/vision_pooled.npz"))
        self.assertTrue(DS.default_paths("/X", "clipL14")["vision"].endswith(
            "feature/20261205_image_embedding_clip-L14/vision_emb_l14.npz"))
        # dual 的纯算术参数量：1152 走 rank-128 瓶颈（647,117），768 直接投影（663,501）
        self.assertEqual(DS._n_vision_dual(1152), 647117)
        self.assertEqual(DS._n_vision_dual(768), 663501)
        for enc, mode, dim, n in (("clipL14", "pool", 768, 295681), ("siglip384", "dual", 1152, 647117),
                                  ("clipL14", "dual", 768, 663501)):
            cfg = DS.V5Config(inputs="both", text="A+B", vision_encoder=enc, vision_mode=mode)
            rows, summ = DS.structure_table(cfg)
            vr = [r for r in rows if r["branch"] == "vision"][0]
            self.assertEqual((cfg.vision_dim, vr["in"], vr["out"], vr["params"]), (dim, dim, 256, n), (enc, mode))
            self.assertEqual(summ["fused_dim"], 768)        # emb 128 + vision 256 + title 128 + plan_sent 128 + plan_tok 128

    def test_cli_defaults_and_yaml(self):
        J = os.path.join
        a = TV.build_parser().parse_args(["train"])
        self.assertEqual((a.vision_encoder, a.vision_mode, a.vision_dropout, a.attn_dropout, a.drop_path),
                         ("siglip384", "dual", 0.05, 0.10, 0.10))
        a2 = TV.build_parser().parse_args(["train", "--vision-encoder", "clipL14", "--vision-mode", "pool"])
        self.assertEqual((a2.vision_encoder, a2.vision_mode), ("clipL14", "pool"))
        y = J(CTR_PLAN, "model", "ctr_rm_v5_siglip_dual.yaml")
        self.assertTrue(os.path.isfile(y), y)
        conf = TV.load_train_config(y)
        self.assertEqual((conf["model"]["vision_encoder"], conf["model"]["vision_mode"]), ("siglip384", "dual"))

    # ---- dual：结构表 ↔ 模型对账 + 前向形状 / 有限性
    def test_dual_structure_matches_model_and_forward(self):
        from code.reward.ctr.model import ctr_rm_v5_img as MI
        D, cfg = self._cfg()
        m = M.CTRRewardModelV5(cfg, tok_table=D.tok_table)
        self.assertIsInstance(m.vision, MI.VisionDual)
        rows, _ = DS.structure_table(cfg)
        vr = [r for r in rows if r["branch"] == "vision"][0]
        self.assertIn("VisionDual", vr["type"])
        self.assertEqual(vr["params"], int(sum(p.numel() for p in m.vision.parameters())))
        self.assertEqual(vr["params"], m.branch_params()["vision"])
        u = np.unique(np.concatenate([D.train_units[:6], D.val_units[:6]])).astype(np.int64)
        b = D.unit_batch(torch.from_numpy(u))
        m.eval()
        with torch.no_grad():
            v, s = m.vision(b), m.score_units(b)
        self.assertEqual(tuple(v.shape), (len(u), cfg.vision_out))
        self.assertTrue(torch.isfinite(v).all() and torch.isfinite(s).all())

    def test_dual_all_false_mask_is_finite(self):
        """整行无图（mask 全 False）→ 输出可学习 empty 向量，前向 / 反向都不许出 NaN。"""
        D, cfg = self._cfg()
        m = M.CTRRewardModelV5(cfg, tok_table=D.tok_table)
        b = dict(D.unit_batch(torch.from_numpy(D.train_units[:4].astype(np.int64))))
        b["vision_mask"] = torch.zeros_like(b["vision_mask"])
        b["n_img"] = torch.zeros_like(b["n_img"])
        m.eval()
        with torch.no_grad():
            v = m.vision(b)
        self.assertTrue(torch.isfinite(v).all())
        self.assertTrue(torch.equal(v, m.vision.seq.empty.unsqueeze(0).expand_as(v)))
        m.train()
        m.vision(b).sum().backward()
        for p in m.vision.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_n_img_feeds_dual_and_struct_proj(self):
        """`n_img` 在主线里被喂两处：struct_proj 的标量通道 + dual 的 cnt_emb（README 已写明这条重复）。"""
        D, cfg = self._cfg()
        m = M.CTRRewardModelV5(cfg, tok_table=D.tok_table).eval()
        b = dict(D.unit_batch(torch.from_numpy(D.train_units[:2].astype(np.int64))))
        n2 = (torch.round(b["n_img"] * D.max_n).long() + 1) % (D.max_n + 1)
        b2 = dict(b)
        b2["n_img"] = n2.to(b["n_img"].dtype) / float(D.max_n)
        with torch.no_grad():
            v0, v1 = m.vision(b), m.vision(b2)
            s0, s1 = m.score_units(b), m.score_units(b2)
        self.assertFalse(torch.allclose(v0, v1))       # dual 的 cnt_emb 吃到 n_img
        self.assertFalse(torch.allclose(s0, s1))       # struct_proj 的标量通道也吃到 n_img

    # ---- P1-1：`n_img` 的分母从 ckpt/config 走，不再硬编码 8（默认仍是 8，逐位不变）
    def test_vision_max_n_denominator_wiring(self):
        """数据侧 `n_img = n_slot / max_n` 的分母必须和模型端还原用的一致：改 max_n 时两边同步。

        - `V5Config.vision_max_n` 落进 config（`V5Data.config()` 写 `int(self.max_n)`），旧 config 缺字段回退 8；
        - 模型端 `VisionDual/VisionV1/VisionPoolCnt/VisionV2` 都按 `cfg.vision_max_n` 还原整数张数；
        - 越界（<=0 视作未设；>MAX_IMAGES 直接报错）不许静默按 8 算。
        """
        from code.reward.ctr.model import ctr_rm_v5_img as MI
        D, cfg = self._cfg()
        # 数据侧 config 写入真实分母；缺字段 / 0 都回退到 8
        self.assertEqual(D.config().vision_max_n, int(D.max_n))
        self.assertEqual(DS.V5Config.from_dict({}).vision_max_n, DS.MAX_IMAGES)
        self.assertEqual(DS.V5Config.from_dict({"vision_max_n": 0}).vision_max_n, DS.MAX_IMAGES)
        for bad in (DS.MAX_IMAGES + 1, -1):
            with self.assertRaisesRegex(ValueError, "vision_max_n"):
                DS.V5Config(vision_max_n=bad)
        # 模型：分母不同 → 同一个 n_img 还原出不同张数（用 cnt_emb 的入参直接观测）
        cfg8 = dataclasses.replace(cfg, vision_max_n=8)
        cfg4 = dataclasses.replace(cfg, vision_max_n=4)
        m8 = M.CTRRewardModelV5(cfg8, tok_table=D.tok_table).eval()
        m4 = M.CTRRewardModelV5(cfg4, tok_table=D.tok_table).eval()
        self.assertEqual((m8.vision.max_n, m4.vision.max_n), (8, 4))
        b = dict(D.unit_batch(torch.from_numpy(D.train_units[:3].astype(np.int64))))
        got = {}
        for tag, m, mx in (("8", m8, 8), ("4", m4, 4)):
            seen = []
            emb = m.vision.cnt_emb if hasattr(m.vision, "cnt_emb") else m.vision.seq.cnt_emb
            orig = emb.forward
            emb.forward = lambda x, _o=orig, _s=seen: (_s.append(x.detach().clone()), _o(x))[1]
            bb = dict(b)
            bb["n_img"] = torch.full_like(b["n_img"], 2.0 / mx)      # 「2 张图」
            with torch.no_grad():
                m.vision(bb)
            emb.forward = orig
            got[tag] = seen[0].tolist()
        self.assertEqual(got["8"], [2, 2, 2])       # 2 / 8 × 8
        self.assertEqual(got["4"], [2, 2, 2])       # 2 / 4 × 4（硬编码 8 时会错成 4）
        # 越界直接报错（模型侧也兜一层：绕过 V5Config 的裸 cfg 不许静默按 8 算）
        class _C:
            vision_max_n = 9
        with self.assertRaisesRegex(ValueError, "vision_max_n"):
            MI._vision_max_n(_C())
        # 旧 ckpt 没这个字段 → 8；新 ckpt 带 4 → 4（strict load 后仍能还原张数）
        for mx in (None, 4):
            c = cfg.to_dict()
            c.pop("vision_max_n", None)
            if mx is not None:
                c["vision_max_n"] = mx
            m = M.CTRRewardModelV5(DS.V5Config.from_dict(c), tok_table=D.tok_table)
            self.assertEqual(m.vision.max_n, 8 if mx is None else mx)
        c_img = MI.ImgV5Config.from_dict({**cfg.to_dict(), "vision_max_n": 4})   # v2 需要 patch_dropout 等 img 侧字段
        for mode, cls in (("pool_cnt", MI.VisionPoolCnt), ("v1", MI.VisionV1), ("v2", MI.VisionV2)):
            self.assertEqual(cls(c_img).max_n, 4, mode)

    # ---- P1-2：用真 ckpt 走一遍 `load_ckpt_img(strict=True)`（README 的「严格加载」要有测试背书）
    REAL_IMG_CKPT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))),
                                 "tmp", "output", "20261212_ctr_v5_vision_best", "ckpt.pt")

    def test_real_img_ckpt_strict_load(self):
        """冻结包 ckpt（20261212_ctr_v5_vision_best）→ key / shape / 数值零差异，且能前向。

        这份 ckpt 是改动前的 `v1_nopos` 结构、config 里没有 `vision_encoder` / `vision_max_n`：
        `load_ckpt_img` 必须按 1152 → siglip384、缺 mode →（ckpt 顶层的 vision_mode）还原，`strict=True` 全过。
        """
        from code.reward.ctr.model import ctr_rm_v5_img as MI
        path = self.REAL_IMG_CKPT
        if not os.path.isfile(path):
            print(f"[skip] 真实 ckpt 不存在：{path}")
            if "pytest" in sys.modules:                     # pytest 驱动时按要求用 pytest.skip
                import pytest
                pytest.skip(f"真实 ckpt 不存在：{path}")
            self.skipTest(f"真实 ckpt 不存在：{path}")
        torch.manual_seed(0)
        m, ck = MI.load_ckpt_img(path)
        sd, want = m.state_dict(), ck["model"]
        self.assertEqual(sorted(sd), sorted(want))           # key 零差异
        bad = [k for k in want if tuple(sd[k].shape) != tuple(want[k].shape)]
        self.assertEqual(bad, [])                            # shape 零差异
        for k in want:                                       # 数值零差异（strict 之外再显式钉一次）
            self.assertTrue(torch.equal(sd[k], want[k]), k)
        self.assertIsInstance(m.vision_x, MI.VisionDual)      # img 侧：父类 legacy 分支已删，变体在 vision_x
        self.assertIsNone(m.vision)
        self.assertEqual((m.cfg.vision_dim, m.cfg.vision_encoder), (1152, "siglip384"))
        self.assertEqual(m.vision_x.max_n, DS.MAX_IMAGES)     # 旧 config 缺 vision_max_n → 8
        # 真实宽度前向：全零输入也要有限、形状对（1152 维瓶颈路径 / cnt_emb / struct 分支都能跑通）
        c = m.cfg
        b = {"ids": torch.zeros(2, len(c.id_fields), dtype=torch.long),
             "n_img": torch.zeros(2, 1),
             "vision": torch.zeros(2, DS.MAX_IMAGES, int(c.vision_dim)),
             "vision_mask": torch.zeros(2, DS.MAX_IMAGES, dtype=torch.bool),
             "title": torch.zeros(2, int(c.title_dim)),
             "plan_sent": torch.zeros(2, 1, int(c.plan_dim)),
             "plan_sent_mask": torch.ones(2, 1, dtype=torch.bool),
             "plan_tok": torch.zeros(2, 2, dtype=torch.long),          # text=A+B：还要 token 级路径 A
             "plan_tok_mask": torch.zeros(2, 2, dtype=torch.bool)}
        with torch.no_grad():
            v, s = m.vision_x(b), m.score_units(b)
        self.assertEqual((tuple(v.shape), tuple(s.shape)), ((2, int(c.vision_out)), (2,)))
        self.assertTrue(torch.isfinite(v).all() and torch.isfinite(s).all())

    # ---- 回退：pool 逐位一致 + 旧 ckpt（没有新字段）能 strict 加载
    def test_pool_rollback_and_old_ckpt(self):
        J = os.path.join
        D, cfg = self._cfg(mode="pool", enc="auto")
        torch.manual_seed(0)
        m = M.CTRRewardModelV5(cfg, tok_table=D.tok_table)
        self.assertIsInstance(m.vision, M.SeqBranch)
        keys = [k for k in m.state_dict() if k.startswith("vision.")]
        self.assertIn("vision.empty", keys)
        self.assertTrue(all(k.startswith(("vision.pool.", "vision.empty")) for k in keys), keys)  # 没有 dual 的注意力权重
        # 模拟改动前的 ckpt：config 里没有 vision_encoder / vision_mode / 三个正则字段
        old = cfg.to_dict()
        for k in ("vision_encoder", "vision_mode", "vision_dropout", "attn_dropout", "drop_path"):
            old.pop(k)
        path = J(self.tmp, "old_v5_ckpt.pt")
        torch.save({"model_class": "CTRRewardModelV5",
                    "model": {k: v.detach().clone() for k, v in m.state_dict().items()},
                    "config": old, "source": {}, "step": 0}, path)
        m2, ck = M.load_ckpt(path, tok_table=D.tok_table)
        self.assertEqual((m2.vision_mode, m2.cfg.vision_mode), ("pool", "pool"))
        self.assertEqual(DS.V5Config.from_dict({**old, "vision_dim": 768}).vision_encoder, "clipL14")
        self.assertEqual(DS.V5Config.from_dict({**old, "vision_dim": 1152}).vision_encoder, "siglip384")
        sd1, sd2 = m.state_dict(), m2.state_dict()
        self.assertEqual(sorted(sd1), sorted(sd2))
        for k in sd1:
            self.assertTrue(torch.equal(sd1[k], sd2[k]), k)
        b = D.unit_batch(torch.from_numpy(np.unique(np.concatenate([D.train_units[:8], D.val_units[:8]])).astype(np.int64)))
        m.eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(m.score_units(b), m2.score_units(b)))

    # ---- plan 臂不受影响 / 底座宽度校验
    def test_plan_arm_has_no_vision_branch(self):
        D = self.data("plan", "A+B")
        cfg = dataclasses.replace(D.cfg, vision_encoder="siglip384", vision_mode="dual", vision_dim=1152)
        rows, _ = DS.structure_table(cfg)
        self.assertFalse([r for r in rows if r["branch"] == "vision"])
        m = M.CTRRewardModelV5(cfg, tok_table=D.tok_table)
        self.assertIsNone(m.vision)

    def test_encoder_dim_mismatch_raises(self):
        with self.assertRaisesRegex(ValueError, "需要 1152 维"):
            SY.make_data(self.S, "both", "A+B", vision_encoder="siglip384")     # 合成特征是 16 维

    def test_vision_mode_unknown(self):
        # 主线非法取值：数据层直接报错（CLI 的 --vision-mode 也有 choices 兜底）
        D, cfg = self._cfg(mode="pool")
        # 模型层对 img 侧消融枚举（v1/v2/v3/...）保持历史行为：退回旧 SeqBranch，不抛错（ImgV5Model 自己接管前向）
        m = M.CTRRewardModelV5(dataclasses.replace(cfg, vision_mode="v9"), tok_table=D.tok_table)
        self.assertEqual(type(m.vision).__name__, "SeqBranch", "v9 应退回旧 SeqBranch")
        self.assertEqual({k.split(".")[1] for k in m.state_dict() if k.startswith("vision.")}, {"pool", "empty"})
        with self.assertRaisesRegex(ValueError, "vision_mode"):
            DS.V5Data(data_dir=self.S["data_dir"], split_dir=self.S["split_dir"], inputs="plan", text="A+B",
                      paths=SY.synth_paths(self.S), qwen_dir=self.S["qwen_dir"], workers=1, features=False,
                      vision_mode="v9")


# ====================================================================== 学习 sanity
LEARN = [("img", "A+B"), ("img", "B"), ("plan", "A+B"), ("plan", "A"), ("plan", "B"), ("plan", "C+B"), ("plan", "C"),
         ("both", "A+B"), ("both", "A"), ("both", "B"), ("both", "C+B"), ("both", "C")]
LEARN_MIN = {"val_inter_auc": 0.70, "val_cross_auc": 0.60, "test_inter_auc": 0.60, "test_cross_auc": 0.55}


class TestLearn(SY.SynthBase, unittest.TestCase):
    """更大的合成集（70 个 train campaign）：每个臂 × 文本路径都真的学得动。阈值故意放松 —— 防的是
    「分支接错 / 梯度断了 / 只学 id 记忆」这类结构性错误，不是在比臂好坏。"""
    n_camp = 70

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        DS._torch().set_num_threads(4)

    def test_learns_signal(self):
        hp = TV.HP(batch=32, lr=5e-3, wd=0.0, dropout=0.0, steps=150, warmup=0.1, eval_every=50, log_every=50, train_eval_pairs=0)
        rows = []
        for inputs, text in LEARN:
            with self.subTest(inputs=inputs, text=text):
                D = SY.make_data(self.S, inputs, text).to("cpu")
                out = os.path.join(self.tmp, f"learn_{inputs}_{TV.compact_text(text)}")
                res = TV.train_one(D, 42, out, hp, log=lambda m: None, train_scores=False, score_bs=256)
                tr = read_jsonl(os.path.join(out, "train_log.jsonl"))
                row = {"inputs": inputs, "text": text, "n_params": res["n_params_trainable"], "best": res["select"]["best_step"],
                       "loss0": tr[0]["loss"], "loss1": tr[-1]["loss"]}
                for sp in ("val", "test"):
                    for k in TV.METRICS4:
                        row[sp + "_" + k] = res[sp][k]
                row["val_log"] = [(r["step"], r["inter_auc"]) for r in read_jsonl(os.path.join(out, "val_log.jsonl"))]
                rows.append(row)
        print("\n[learn] inputs  text   params  loss(首50步→末50步)   val inter / cross      test inter / cross   val inter-AUC 轨迹")
        for r in rows:
            print("[learn] %-5s  %-4s  %7d  %.3f → %.3f            %.3f / %.3f        %.3f / %.3f      %s"
                  % (r["inputs"], r["text"], r["n_params"], r["loss0"], r["loss1"], r["val_inter_auc"], r["val_cross_auc"],
                     r["test_inter_auc"], r["test_cross_auc"], " ".join("%d:%.3f" % (s, a) for s, a in r["val_log"])))
        for r in rows:
            for k, lo in LEARN_MIN.items():
                self.assertIsNotNone(r[k], (r["inputs"], r["text"], k))
                self.assertGreater(r[k], lo, (r["inputs"], r["text"], k))
            self.assertLess(r["loss1"], r["loss0"], r)
            self.assertEqual([s for s, _ in r["val_log"]], [50, 100, 150])
            self.assertIn(r["best"], (50, 100, 150))


# ====================================================================== 缺陷回归测试（F1-F4, F6-F9, F12, F13, OCR）
class TestRegressions(ModelBase, unittest.TestCase):
    feat_args = TestCli.feat_args
    train_args = staticmethod(TestCli.train_args)
    run_cli = TestCli.run_cli

    def test_f1_manifest_skip_and_exact_seeds(self):
        """F1: done.json 只有 manifest 一致且产物齐全才跳过；否则重训。harness 只传期望 seed，不混入旧 seed。"""
        J = os.path.join
        out = J(self.tmp, "f1_run")
        self.run_cli(["train", "--inputs", "img", "--out", out] + self.feat_args() + self.train_args(**{"--seeds": ["42"]}))
        md = J(out, "img")
        dn = read_json(J(md, "seed42", "done.json"))
        self.assertEqual(dn["status"], "done")
        self.assertIn("manifest", dn)
        t0 = os.path.getmtime(J(md, "seed42", "ckpt.pt"))

        # 1) 相同配置重跑 → 跳过（ckpt 不动）
        so = self.run_cli(["train", "--inputs", "img", "--out", out] + self.feat_args() + self.train_args(**{"--seeds": ["42"]}))
        self.assertIn("skip ", so)
        self.assertEqual(os.path.getmtime(J(md, "seed42", "ckpt.pt")), t0)

        # 2) 删掉必需产物 scores_test.npz → 不能跳过，重训并补齐
        os.remove(J(md, "seed42", "scores_test.npz"))
        so = self.run_cli(["train", "--inputs", "img", "--out", out] + self.feat_args() + self.train_args(**{"--seeds": ["42"]}))
        self.assertNotIn("skip ", so)
        self.assertTrue(os.path.isfile(J(md, "seed42", "scores_test.npz")))

        # 3) 超参变化（--lr 5e-3）→ manifest 不一致，重训
        so = self.run_cli(["train", "--inputs", "img", "--out", out] + self.feat_args()
                          + self.train_args(**{"--seeds": ["42"], "--lr": "5e-3"}))
        self.assertNotIn("skip ", so)

        # 4) 目录下遗留未要求的 seed99 分数 → harness 只汇总本次 --seeds 42
        stale = J(md, "seed99")
        os.makedirs(stale, exist_ok=True)
        for sp in ("val", "test"):
            shutil.copyfile(J(md, "seed42", f"scores_{sp}.npz"), J(stale, f"scores_{sp}.npz"))
        self.run_cli(["train", "--inputs", "img", "--out", out] + self.feat_args() + self.train_args(**{"--seeds": ["42"]}))
        self.assertEqual(read_json(J(md, "eval_v5.json"))["meta"]["seeds"], [42])
        self.assertEqual(read_json(J(md, "settings.json"))["seeds_done"], [42])

    def test_f2_harness_failure_and_mismatch_fail_arm(self):
        """F2: harness 失败、缺 seed 或点估计不一致 → 臂标 eval_failed、非零退出、根 done.json 记 partial。"""
        J = os.path.join
        out = J(self.tmp, "f2_run")
        orig_eval = H.evaluate

        def bad_point(*a, **kw):
            r = orig_eval(*a, **kw)
            r["metrics"]["test"]["inter_auc"]["per_seed"]["42"]["point"] += 0.05
            return r

        with unittest.mock.patch.object(H, "evaluate", side_effect=bad_point):
            with self.assertRaises(SystemExit):
                self.run_cli(["train", "--inputs", "img", "--out", out] + self.feat_args() + self.train_args())
        self.assertEqual(read_json(J(out, "img", "settings.json"))["status"], "eval_failed")
        self.assertEqual(read_json(J(out, "done.json"))["status"], "failed")
        self.assertEqual(read_json(J(out, "settings.json"))["arms_failed"], ["img"])

        # 另一个臂成功、img 因 harness 失败 → 根 done.json 记 partial
        out2 = J(self.tmp, "f2_partial")
        self.run_cli(["train", "--inputs", "plan", "--out", out2] + self.feat_args() + self.train_args())
        with unittest.mock.patch.object(H, "evaluate", side_effect=RuntimeError("harness down")):
            with self.assertRaises(SystemExit):
                self.run_cli(["train", "--inputs", "img", "--out", out2] + self.feat_args() + self.train_args())
        self.assertEqual(read_json(J(out2, "img", "settings.json"))["status"], "eval_failed")
        self.assertEqual(read_json(J(out2, "done.json"))["status"], "partial")
        self.assertEqual(read_json(J(out2, "settings.json"))["arms_failed"], ["img"])

    def test_f3_score_restores_source_verifies_fingerprints_and_recomputes(self):
        """F3: score 默认从 ckpt 恢复来源并校验指纹；重打分后重算 metrics/harness，--eval-harness off 时删旧 eval_v5.*。"""
        J = os.path.join
        out = J(self.tmp, "f3_run")
        self.run_cli(["train", "--inputs", "img", "--out", out] + self.feat_args() + self.train_args())
        ck_path = J(out, "img", "seed42", "ckpt.pt")
        ck = load_ck(ck_path)
        self.assertIn("source", ck)
        self.assertIn("fingerprints", ck)

        # 不传 --data-dir / --split-dir / 特征路径：自动从 ckpt 恢复并重算 metrics + eval_v5.json
        rescore_dir = J(self.tmp, "f3_rescore")
        self.run_cli(["score", "--ckpt", ck_path, "--split", "val", "test", "--score-bs", "64",
                      "--eval-B", "20", "--out-dir", rescore_dir, "--device", "cpu", "--allow-cpu", "--threads", "4"])
        self.assertTrue(os.path.isfile(J(rescore_dir, "metrics.json")))
        self.assertTrue(os.path.isfile(J(rescore_dir, "eval_v5.json")))
        self.assertEqual(read_json(J(rescore_dir, "metrics.json"))["harness"]["cross_check"], "ok")

        # --eval-harness off 时删除旧 eval_v5.*
        self.run_cli(["score", "--ckpt", ck_path, "--split", "val", "test", "--score-bs", "64",
                      "--eval-harness", "off", "--out-dir", rescore_dir, "--device", "cpu", "--allow-cpu", "--threads", "4"])
        self.assertFalse(os.path.exists(J(rescore_dir, "eval_v5.json")))
        self.assertFalse(os.path.exists(J(rescore_dir, "eval_v5_report.md")))
        self.assertEqual(read_json(J(rescore_dir, "metrics.json"))["harness"]["status"], "off")

        # 篡改特征文件 → 指纹不匹配直接失败
        bad_vis = J(self.tmp, "bad_vision.npz")
        shutil.copyfile(SY.synth_paths(self.S)["vision"], bad_vis)
        with open(bad_vis, "ab") as f:
            f.write(b"\x00")
        with self.assertRaisesRegex(ValueError, "指纹不匹配"):
            self.run_cli(["score", "--ckpt", ck_path, "--vision-npz", bad_vis, "--split", "val",
                          "--out-dir", rescore_dir, "--device", "cpu", "--allow-cpu"])

    def test_f4_negative_steps_rejected(self):
        """F4: 负 --steps 在 CLI、make_hp、train_one 三层都被拒绝，不会零步写 done。"""
        J = os.path.join
        bad = J(self.tmp, "f4_neg_steps")
        with self.assertRaises(SystemExit):
            self.run_cli(["train", "--inputs", "img", "--steps", "-1", "--out", bad] + self.feat_args())
        self.assertFalse(os.path.exists(bad))
        ap = TV.build_parser()
        with self.assertRaises(SystemExit):
            TV.make_hp(ap.parse_args(["train", "--steps", "-2"]))
        D = self.data("img", "B")
        with self.assertRaisesRegex(ValueError, "steps"):
            TV.train_one(D, 42, J(self.tmp, "f4_t1"), TV.HP(steps=-1), log=lambda m: None)

    def test_f6_invalid_val_selection_fails_seed(self):
        """F6: val inter-AUC 全部无定义时 seed 直接失败（done.json=invalid_selection 且不进 arms_summary）。"""
        J = os.path.join
        D = self.data("img", "B")
        sd = J(self.tmp, "f6_arm", "seed42")
        hp = TV.HP(batch=16, lr=1e-2, wd=0.0, steps=2, eval_every=1, log_every=1, train_eval_pairs=10)
        with self.assertRaisesRegex(RuntimeError, "无法选模"):
            TV.train_one(D, 42, sd, hp, log=lambda m: None,
                         val_fn=lambda m: {"inter_auc": float("nan"), "cross_auc": 0.5},
                         train_fn=lambda m: {"inter_auc": 0.5, "cross_auc": 0.5, "overall_auc": 0.5, "n_pairs": 10})
        self.assertEqual(read_json(J(sd, "done.json"))["status"], "invalid_selection")
        self.assertFalse(os.path.exists(J(sd, "ckpt.pt")))

    def test_f7_frozen_hp_md5_includes_result_affecting_fields(self):
        """F7: eval_every / score_bs / no_tf32 / deterministic / seeds 进 frozen_hp_md5；纯监控字段不进。"""
        base = TV.HP(eval_every=10, score_bs=64, log_every=5, train_eval_pairs=20, eval_sample_seed=0)
        extra = {"no_tf32": False, "deterministic": True, "seeds": [42]}
        _, m0 = base.frozen(extra)
        self.assertEqual(m0, TV.HP(eval_every=10, score_bs=64, log_every=99, train_eval_pairs=1, eval_sample_seed=7).frozen(extra)[1])
        self.assertNotEqual(m0, TV.HP(eval_every=20, score_bs=64).frozen(extra)[1])
        self.assertNotEqual(m0, TV.HP(eval_every=10, score_bs=128).frozen(extra)[1])
        self.assertNotEqual(m0, base.frozen({**extra, "no_tf32": True})[1])
        self.assertNotEqual(m0, base.frozen({**extra, "deterministic": False})[1])
        self.assertNotEqual(m0, base.frozen({**extra, "seeds": [42, 43]})[1])

    def test_f8_canonical_val_selection_and_restore_mismatch(self):
        """F8: val 选模用 canonical_units；ckpt 复原后 val inter-AUC 不一致直接失败。"""
        D = self.data("img", "B")
        self.assertTrue(np.array_equal(TV.canonical_units(D),
                                       np.unique(np.concatenate([D.train_units, D.val_units, D.test_units]))))
        sd = os.path.join(self.tmp, "f8_bad")
        hp = TV.HP(batch=16, lr=1e-2, wd=0.0, steps=1, eval_every=1, log_every=1, train_eval_pairs=10)
        orig_score_splits = TV.score_splits

        def bad_score_splits(D_, m_, bs_, want_):
            out = orig_score_splits(D_, m_, bs_, want_)
            u, s = out["val"]
            out["val"] = (u, -s)                                                # 翻转分数 → 复原后 val inter-AUC 不一致
            return out

        with unittest.mock.patch.object(TV, "score_splits", side_effect=bad_score_splits):
            with self.assertRaisesRegex(RuntimeError, "不一致"):
                TV.train_one(D, 42, sd, hp, log=lambda m: None, train_scores=False, score_bs=64)

    def test_f9_f12_f13_and_ocr_cli(self):
        """F9 deterministic 开关、F12 weighted BCE 防 0*NaN、F13 img+A 不读 Qwen 表、--ocr on|off CLI。"""
        ap = TV.build_parser()
        self.assertTrue(ap.parse_args(["train"]).deterministic)
        self.assertFalse(ap.parse_args(["train", "--no-deterministic"]).deterministic)

        # F12: 0 * NaN 不污染有效样本
        sa = torch.tensor([float("nan"), 1.0], requires_grad=True)
        sb = torch.tensor([0.0, 0.0], requires_grad=True)
        y = torch.tensor([1.0, 1.0])
        w = torch.tensor([0.0, 1.0])
        loss = M.pairwise_bce(sa, sb, y, w)
        self.assertTrue(torch.isfinite(loss))

        # F13: img + A 的 ckpt load_ckpt 不调用 load_qwen_embed
        D_img = self.data("img", "A")
        m_img = M.CTRRewardModelV5(D_img.cfg)
        ckp = os.path.join(self.tmp, "img_a.pt")
        M.save_ckpt(ckp, m_img)
        with unittest.mock.patch("code.reward.ctr.data.dataset_v5.load_qwen_embed", side_effect=AssertionError("不应读 Qwen 表")):
            m_loaded, _ = M.load_ckpt(ckp)
        self.assertEqual(m_loaded.cfg.inputs, "img")

        # --ocr on|off: both 默认 both（无 OCR），--ocr on 生成 both_ocr（有 OCR）
        J = os.path.join
        out = J(self.tmp, "ocr_cli")
        self.run_cli(["train", "--inputs", "both", "--ocr", "on", "--out", out] + self.feat_args() + self.train_args())
        st = read_json(J(out, "both_ocr", "settings.json"))
        self.assertTrue(st["ocr"])
        self.assertEqual(sorted(k for k, v in st["need"].items() if v),
                         ["ocr_sent", "ocr_tok", "plan_sent", "plan_tok", "title", "vision"])

    def test_eval_cluster_default_dyadic(self):
        """A: train/score 的 --eval-cluster 默认为 dyadic，且接受 dyadic 作为合法选项。"""
        ap = TV.build_parser()
        self.assertEqual(ap.parse_args(["train"]).eval_cluster, "dyadic")
        self.assertEqual(ap.parse_args(["score", "--ckpt", "dummy.pt"]).eval_cluster, "dyadic")
        self.assertEqual(ap.parse_args(["train", "--eval-cluster", "dyadic"]).eval_cluster, "dyadic")
        self.assertEqual(ap.parse_args(["score", "--ckpt", "dummy.pt", "--eval-cluster", "dyadic"]).eval_cluster, "dyadic")

    def test_r1_arms_summary_excludes_failed_arm_missing_done_and_extra_seed(self):
        """R1: arms_summary 只收 status=done 臂、有 done.json 的本次 seed，并记录 excluded。"""
        J = os.path.join
        out = J(self.tmp, "r1_summary")
        self.run_cli(["train", "--inputs", "img", "--out", out] + self.feat_args() + self.train_args())
        self.run_cli(["train", "--inputs", "both", "--eval-harness", "off", "--out", out]
                     + self.feat_args() + self.train_args())
        # img 下造一个缺 done.json 的 seed43，和一个不在本次 seeds=[42] 的 seed44
        shutil.copytree(J(out, "img", "seed42"), J(out, "img", "seed43"))
        os.remove(J(out, "img", "seed43", "done.json"))
        shutil.copytree(J(out, "img", "seed42"), J(out, "img", "seed44"))
        m44 = read_json(J(out, "img", "seed44", "metrics.json"))
        m44["seed"] = 44
        TV.dump_json(J(out, "img", "seed44", "metrics.json"), m44)
        # plan 臂标 eval_failed，且带一个旧 eval_v5.json
        shutil.copytree(J(out, "img"), J(out, "plan"))
        st_plan = read_json(J(out, "plan", "settings.json"))
        st_plan["status"] = "eval_failed"
        st_plan["inputs"] = "plan"
        TV.dump_json(J(out, "plan", "settings.json"), st_plan)

        TV.write_arms_summary(out, lambda m: None, expected_seeds=[42])
        summ = read_json(J(out, "arms_summary.json"))
        self.assertEqual(sorted(k for k in summ if k != "excluded"), ["both", "img"])
        self.assertEqual(sorted(summ["img"]["seeds"]), ["42"])
        self.assertIsNone(summ["both"]["eval_v5"])
        self.assertEqual(summ["both"]["settings"]["harness"], "off")
        ex = summ["excluded"]
        self.assertTrue(any(e["arm"] == "plan" and "eval_failed" in e["reason"] for e in ex))
        self.assertTrue(any(e["arm"] == "img" and e.get("seed") == "seed43" and "done.json" in e["reason"] for e in ex))
        self.assertTrue(any(e["arm"] == "img" and e.get("seed") == 44 and "seeds" in e["reason"] for e in ex))
        md = read_text(J(out, "arms_summary.md"))
        self.assertIn("## Excluded", md)
        self.assertIn("`--eval-harness off`", md)

    def test_r2_nan_point_fails_cross_check_and_marks_eval_failed(self):
        """R2: harness 返回 NaN 点估计时 cross_check 必须失败，且臂被标为 eval_failed。"""
        J = os.path.join
        # 1) 直接测 attach_harness 对 NaN 点估计的拦截
        metrics = {"val": {m: 0.5 for m in TV.METRICS4}, "test": {m: 0.5 for m in TV.METRICS4}}
        nan_res = {
            "meta": {"B": 10, "cluster": "dyadic", "bootstrap_seed": 0, "seeds": [42]},
            "metrics": {
                w: {m: {"point": float("nan") if (w == "test" and m == "inter_auc") else 0.5,
                        "per_seed": {"42": {"point": float("nan") if (w == "test" and m == "inter_auc") else 0.5,
                                            "ci95": None, "half_width": None}},
                        "n_pairs": 10}
                    for m in TV.METRICS4}
                for w in ("val", "test")
            },
        }
        TV.attach_harness(nan_res, "ok", 42, metrics, lambda m: None)
        self.assertNotEqual(metrics["harness"]["cross_check"], "ok")
        self.assertIn("mismatch", metrics["harness"]["cross_check"])

        # 2) 端到端 train CLI：eval 返回 NaN → 臂标 eval_failed 且非零退出
        out = J(self.tmp, "r2_nan")
        orig_eval = H.evaluate

        def nan_eval(split_dir, score_files, **kw):
            r = orig_eval(split_dir, score_files, **kw)
            r["metrics"]["test"]["inter_auc"]["point"] = float("nan")
            r["metrics"]["test"]["inter_auc"]["per_seed"]["42"]["point"] = float("nan")
            return r

        with unittest.mock.patch.object(H, "evaluate", side_effect=nan_eval):
            with self.assertRaises(SystemExit):
                self.run_cli(["train", "--inputs", "img", "--eval-harness", "import", "--out", out]
                             + self.feat_args() + self.train_args())
        self.assertEqual(read_json(J(out, "img", "settings.json"))["status"], "eval_failed")

    def test_r3_tok_source_read_secs_excluded_from_config_md5(self):
        """R3: tok_source 不含 read_secs，config_md5 对 read_secs 不敏感，对真实内容字段敏感。"""
        D1 = SY.make_data(self.S, "plan", "A+B")
        D2 = SY.make_data(self.S, "plan", "A+B")
        self.assertNotIn("read_secs", D1.tok_source)
        self.assertNotIn("read_secs", D1.cfg.tok_source)
        hp = TV.HP(steps=1)
        m1 = TV.build_seed_manifest(D1, 42, hp, 1, True)["config_md5"]
        m2 = TV.build_seed_manifest(D2, 42, hp, 1, True)["config_md5"]
        self.assertEqual(m1, m2)
        D1.cfg.tok_source["read_secs"] = 0.1
        D2.cfg.tok_source["read_secs"] = 99.9
        self.assertEqual(
            TV.build_seed_manifest(D1, 42, hp, 1, True)["config_md5"],
            TV.build_seed_manifest(D2, 42, hp, 1, True)["config_md5"],
        )
        for k, v in (("model_dir", "/other/qwen"), ("shard", "other.safetensors"),
                     ("dtype", "F16"), ("shape", [SY.V_ROWS + 1, SY.V_DIM])):
            D_mut = SY.make_data(self.S, "plan", "A+B")
            D_mut.cfg.tok_source[k] = v
            self.assertNotEqual(TV.build_seed_manifest(D_mut, 42, hp, 1, True)["config_md5"], m1, k)

    def test_r4_code_md5_includes_harness_and_v2_eval(self):
        """R4: CODE_FILES 包含 eval_harness_v5.py 与 ctr_rm_v2_eval.py，改动它们会改变 code_md5。"""
        names = {os.path.basename(f) for f in TV.CODE_FILES}
        self.assertIn("eval_harness_v5.py", names)
        self.assertIn("ctr_rm_v2_eval.py", names)
        d = os.path.join(self.tmp, "r4_code")
        os.makedirs(d, exist_ok=True)
        for fn in names:
            with open(os.path.join(d, fn), "w", encoding="utf-8") as f:
                f.write(f"# {fn} v1\n")
        m0 = TV.code_md5(d)
        self.assertEqual(set(m0), names)
        with open(os.path.join(d, "eval_harness_v5.py"), "w", encoding="utf-8") as f:
            f.write("# eval_harness_v5.py v2\n")
        m1 = TV.code_md5(d)
        self.assertNotEqual(m1, m0)
        with open(os.path.join(d, "ctr_rm_v2_eval.py"), "w", encoding="utf-8") as f:
            f.write("# ctr_rm_v2_eval.py v2\n")
        m2 = TV.code_md5(d)
        self.assertNotEqual(m2, m1)
        os.remove(os.path.join(d, "ctr_rm_v2_eval.py"))
        m3 = TV.code_md5(d)
        self.assertNotIn("ctr_rm_v2_eval.py", m3)

    def test_r4_real_layout_code_md5(self):
        """真实目录布局下 TV.code_md5() 不带参数返回全部 6 个键，缺失文件时报错。"""
        m_real = TV.code_md5()
        self.assertEqual(set(m_real), {"dataset_v5.py", "ctr_rm_v5.py", "ctr_rm_trainer.py",
                                       "train_ctr_rm_v5.py", "eval_harness_v5.py", "ctr_rm_v2_eval.py"})
        self.assertEqual(len(m_real), 6)
        with self.assertRaises(FileNotFoundError):
            TV.code_md5(files=("nonexistent_file.py",))

    def test_r4_trainer_change_updates_manifest(self):
        """R4: 只修改 trainer/ctr_rm_trainer.py 也会改变 build_seed_manifest()["code_md5"]。"""
        import shutil
        from unittest import mock

        tmp_ctr = os.path.join(self.tmp, "r4_trainer_ctr")
        for rel in TV.CODE_FILES:
            src = os.path.join(TV.CTR_ROOT, rel)
            dst = os.path.join(tmp_ctr, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)

        D = self.data("img", "B")
        hp = TV.HP(batch=16, lr=1e-2, wd=0.0, steps=1, eval_every=1, log_every=1, train_eval_pairs=10)
        with mock.patch.object(TV, "CTR_ROOT", tmp_ctr):
            man0 = TV.build_seed_manifest(D, 42, hp, 1, True)
            with open(os.path.join(tmp_ctr, "trainer/ctr_rm_trainer.py"), "a", encoding="utf-8") as f:
                f.write("\n# trainer touch\n")
            man1 = TV.build_seed_manifest(D, 42, hp, 1, True)

        self.assertNotEqual(man0["code_md5"], man1["code_md5"])
        self.assertNotEqual(man0["code_md5"]["ctr_rm_trainer.py"], man1["code_md5"]["ctr_rm_trainer.py"])

    def test_r5_truncated_ckpt_scores_jsonl_rejected(self):
        """R5: 截断的 ckpt.pt / scores_*.npz / *_log.jsonl 不能通过 _seed_artifacts_ok。"""
        J = os.path.join
        D = self.data("img", "B")
        sd = J(self.tmp, "r5_seed42")
        hp = TV.HP(batch=16, lr=1e-2, wd=0.0, steps=1, eval_every=1, log_every=1, train_eval_pairs=10)
        TV.train_one(D, 42, sd, hp, log=lambda m: None, train_scores=True, score_bs=64)
        man = TV.build_seed_manifest(D, 42, hp, 1, True)
        self.assertTrue(TV._seed_artifacts_ok(sd, 42, 1, True, man, D=D)[0])
        self.assertTrue(TV._seed_artifacts_ok(sd, 42, 1, True, man)[0])

        for fn in ("ckpt.pt", "scores_val.npz", "val_log.jsonl"):
            p = J(sd, fn)
            with open(p, "rb") as f:
                raw = f.read()
            try:
                with open(p, "wb") as f:
                    f.write(raw[:max(1, len(raw) // 2)])
                ok, _ = TV._seed_artifacts_ok(sd, 42, 1, True, man, D=D)
                self.assertFalse(ok, fn)
            finally:
                with open(p, "wb") as f:
                    f.write(raw)

    def test_r6_eval_B_zero_has_ci_false(self):
        """R6: --eval-B 0 时 metrics / settings / arms_summary 里 has_ci 全部为 false。"""
        J = os.path.join
        out = J(self.tmp, "r6_b0")
        self.run_cli(["train", "--inputs", "img", "--out", out] + self.feat_args()
                     + self.train_args(**{"--eval-B": "0"}))
        self.assertFalse(read_json(J(out, "img", "seed42", "metrics.json"))["harness"]["has_ci"])
        self.assertFalse(read_json(J(out, "img", "settings.json"))["has_ci"])
        self.assertFalse(read_json(J(out, "settings.json"))["arms"]["img"]["has_ci"])
        self.assertFalse(read_json(J(out, "arms_summary.json"))["img"]["settings"]["has_ci"])

    def test_r7_score_multi_ckpt_same_out_dir_raises(self):
        """R7: score 一次传多个 ckpt 且输出目录相同时直接报错，避免互相覆盖。"""
        J = os.path.join
        D = self.data("img", "B")
        hp = TV.HP(batch=16, lr=1e-2, wd=0.0, steps=1, eval_every=1, log_every=1, train_eval_pairs=10)
        d42 = J(self.tmp, "r7_s42")
        d43 = J(self.tmp, "r7_s43")
        TV.train_one(D, 42, d42, hp, log=lambda m: None, train_scores=False, score_bs=64)
        TV.train_one(D, 43, d43, hp, log=lambda m: None, train_scores=False, score_bs=64)
        ck42, ck43 = J(d42, "ckpt.pt"), J(d43, "ckpt.pt")
        with self.assertRaisesRegex(ValueError, "输出目录"):
            self.run_cli(["score", "--ckpt", ck42, ck43, "--out-dir", J(self.tmp, "r7_shared"), "--split", "val"]
                         + self.feat_args())
        with self.assertRaisesRegex(ValueError, "输出目录"):
            self.run_cli(["score", "--ckpt", ck42, ck42, "--split", "val"] + self.feat_args())


if __name__ == "__main__":
    unittest.main()
