#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CTR RM v5 融合结构开关单测（CPU + 合成数据；不读真实数据、不联网、不用 GPU）。

覆盖本轮三个开关（`V5Config.modality_dropout` / `plan_xattn` / `gate`，见 `model/ctr_rm_v5_fusion.py`）：

  * 形状 / 参数：各开关单独与组合打开时 `score_units` 返回 `(B,)`、`fused_dim` 与
    `structure_table` 逐项对账（`test_structure_table_with_switches`、`test_shapes_and_grads`）；
  * 掩码：cross-attn 的 key/value 掩码真的屏蔽 padding 图、整行无图 / 无 plan 时前向与反向都有限值
    （`test_xattn_mask_semantics`）；视觉 `encode` 与 `forward` 的读出逐位相同（`test_vision_encode_matches_forward`）；
  * eval 下恒等：`modality_dropout` 在 `eval()` 时与 0 完全一致（同 seed 的 state_dict 也逐张量相等）、
    训练期确实改变输出；`gate` 初始 `2·sigmoid(0)=1.0` 时与无门控模型 eval 输出逐位相同并保持确定性
    （`test_dropout_eval_identity`、`test_gate_identity_and_determinism`）；
  * 默认路径：三个开关全关时**不新增任何张量/键**，且与「config 里没有这三个字段的旧 ckpt」同 seed 构造
    出的 state_dict 逐张量相等（`test_switches_off_is_bit_identical`）；
  * 配置面：yaml 键 → argparse 默认值、非法组合在 `V5Config` 阶段就报错、ckpt 存读复原开关。

跑法：.venv/bin/python -m pytest code/reward/ctr/tests/test_v5_fusion.py -q
     （或 OMP_NUM_THREADS=8 .venv/bin/python code/reward/ctr/tests/test_v5_fusion.py）
"""
import argparse
import dataclasses
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.data import dataset_v5 as DS  # noqa: E402
from code.reward.ctr.tests import v5_synth as SY  # noqa: E402
from code.tools.train_config import apply_config  # noqa: E402

torch = None      # setUpClass 里 import（FUSE 上冷启动慢，一个进程只做一次）
M = None
FUS = None

ALL_OFF = {"modality_dropout": 0.0, "plan_xattn": False, "gate": False}
SWITCHES = ({"modality_dropout": 0.15}, {"plan_xattn": True}, {"gate": True},
            {"modality_dropout": 0.15, "plan_xattn": True, "gate": True})


def cfg_dual(D, **over):
    """合成数据的 cfg 改成定案视觉读出（dual）+ 本轮开关；`plan_xattn` 只允许 dual。"""
    base = dict(ALL_OFF)
    base.update(over)
    return dataclasses.replace(D.cfg, vision_mode="dual", **base)


class FusionBase(SY.SynthBase):
    """合成 both 臂数据（vision_mode=dual）+ 构造模型的快捷方式。"""

    n_camp = None
    _DATA = None

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        global torch, M, FUS
        torch = DS._torch()
        torch.set_num_threads(4)
        from code.reward.ctr.model import ctr_rm_v5, ctr_rm_v5_fusion
        M, FUS = ctr_rm_v5, ctr_rm_v5_fusion
        cls._DATA = SY.make_data(cls.S, "both", "A+B").to("cpu")

    def setUp(self):
        super().setUp()
        torch.manual_seed(0)

    def data(self):
        return self._DATA

    def model(self, seed=0, **over):
        """同 seed 构造（构造顺序 / RNG 消耗可用于逐位对比）。"""
        D = self.data()
        torch.manual_seed(seed)
        return M.CTRRewardModelV5(cfg_dual(D, **over), tok_table=D.tok_table)

    def batch(self, n=12):
        D = self.data()
        u = np.unique(np.concatenate([D.train_units[:n], D.val_units[:2]])).astype(np.int64)[:n]
        return D.unit_batch(torch.from_numpy(u))


class TestFusionStructure(FusionBase, unittest.TestCase):

    def test_switches_off_is_bit_identical(self):
        """全关：不新增张量/键；与「旧 config（没有这三个字段）」同 seed 的 state_dict 逐张量相等。"""
        D = self.data()
        torch.manual_seed(0)
        m_new = M.CTRRewardModelV5(cfg_dual(D), tok_table=D.tok_table)
        old = {k: v for k, v in cfg_dual(D).to_dict().items()
               if k not in ("modality_dropout", "plan_xattn", "gate")}
        torch.manual_seed(0)
        m_old = M.CTRRewardModelV5(DS.V5Config.from_dict(old), tok_table=D.tok_table)
        sd_new, sd_old = m_new.state_dict(), m_old.state_dict()
        self.assertEqual(list(sd_new), list(sd_old))
        for k in sd_new:
            self.assertTrue(torch.equal(sd_new[k], sd_old[k]), f"state_dict[{k}] 不逐位相等")
        self.assertEqual(m_new.n_params, m_old.n_params)
        for name in ("plan_xattn", "gates"):
            self.assertIsNone(getattr(m_new, name))
        self.assertEqual(m_new.modality_dropout, 0.0)
        self.assertNotIn("gates", m_new.branch_params())

    def test_shapes_and_grads(self):
        """每个开关单独 / 组合打开：分数形状、fused_dim、梯度有限且能回传到新参数。"""
        D = self.data()
        base = self.model()
        for over in SWITCHES:
            with self.subTest(**over):
                m = self.model(**over)
                b = self.batch()
                m.train()
                s = m.score_units(b)
                self.assertEqual(tuple(s.shape), (b["ids"].shape[0],))
                self.assertEqual(s.dtype, torch.float32)
                s.pow(2).mean().backward()
                self.assertEqual(m.fused_dim, base.fused_dim + (D.cfg.vision_out if over.get("plan_xattn") else 0))
                self.assertEqual(m.fused_dim, m.mlp[0].in_features)
                if over.get("plan_xattn"):
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                        for p in m.plan_xattn.parameters()))
                if over.get("gate"):
                    self.assertEqual(len(m.gates.names), len(m.branch_names()))
                    self.assertTrue(torch.isfinite(m.gates.logit[m.gates.names[0]].grad))

    def test_structure_table_with_switches(self):
        """structure_table 的纯算术与实例化模型对账（含新增的 plan_xattn / gates 两行）。"""
        D = self.data()
        for over in SWITCHES:
            with self.subTest(**over):
                m = self.model(**over)
                rows, summ = DS.structure_table(cfg_dual(D, **over))
                tot = sum(p.numel() for p in m.parameters())
                self.assertEqual((summ["n_params_trainable"], m.n_params, tot), (tot, tot, tot))
                self.assertEqual(sum(r["params"] for r in rows if r["trainable"]), tot)
                got = {}
                for r in rows:
                    if r["trainable"]:
                        got[r["branch"]] = got.get(r["branch"], 0) + r["params"]
                got["title_proj"] = got.pop("title", 0)
                got = {k: v for k, v in got.items() if v}
                self.assertEqual(got, m.branch_params())
                self.assertEqual(summ["fused_dim"], m.fused_dim)
                branches = [r["branch"] for r in rows]
                self.assertEqual("plan_xattn" in branches, bool(over.get("plan_xattn")))
                self.assertEqual("gates" in branches, bool(over.get("gate")))

    def test_ckpt_roundtrip_keeps_switches(self):
        """ckpt 里存了开关，严格加载复原的是同一个模型（新增参数不能丢/多）。"""
        D = self.data()
        m = self.model(modality_dropout=0.15, plan_xattn=True, gate=True)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "ckpt.pt")
            M.save_ckpt(path, m, extra="fusion")
            m2, ck = M.load_ckpt(path, tok_table=D.tok_table, device="cpu")
        self.assertEqual((ck["config"]["plan_xattn"], ck["config"]["gate"], ck["config"]["modality_dropout"]),
                         (True, True, 0.15))
        self.assertEqual(m2.n_params, m.n_params)
        for k, v in m.state_dict().items():
            self.assertTrue(torch.equal(v, m2.state_dict()[k]), k)
        self.assertEqual(float(m2.modality_dropout), 0.15)

    def test_fingerprint_catches_fusion_switches(self):
        """resume 指纹必须区分只在 fusion 三项上不同的配置（`modality_dropout` 不改任何张量）。"""
        from code.reward.ctr.trainer import ctr_rm_trainer as TR

        def fp(**over):
            m = self.model(**over)
            args = TR.TrainingArguments(output_dir=os.path.join(self.S["data_dir"], "fp_probe"))
            return TR.Trainer(model=m, args=args, log_fn=lambda *a, **k: None).config_fingerprint()

        base = fp()
        p = fp(modality_dropout=0.15)              # 张量与 base 完全相同：只能靠 fusion 字段区分
        self.assertEqual(base["model_structure_md5"], p["model_structure_md5"])
        self.assertEqual(base["n_model_tensors"], p["n_model_tensors"])
        self.assertNotEqual(base, p, "modality_dropout 只改融合行为，指纹必须显式纳入")
        self.assertEqual(p["fusion"]["modality_dropout"], 0.15)
        self.assertEqual(p["fusion"]["plan_xattn"], False)
        self.assertEqual(p["fusion"]["gate"], False)
        self.assertEqual(p["fusion"]["fused_dim"], int(self.model().fused_dim))
        for over in ({"plan_xattn": True}, {"gate": True}):
            got = fp(**over)
            self.assertNotEqual(got, base)
            self.assertNotEqual(got["fusion"], base["fusion"])


class TestCrossAttn(FusionBase, unittest.TestCase):

    def test_vision_encode_matches_forward(self):
        """VisionV1.encode 的读出与 forward 逐位相同（拆 encode/readout 不能改变视觉分支数值）。"""
        m = self.model(plan_xattn=True)
        b = self.batch()
        m.eval()
        with torch.no_grad():
            out_f = m.vision(b)
            out_e, h, mask = m.vision.encode(b)
            n = torch.round(b["n_img"].squeeze(-1) * m.vision.max_n).long()
            out_r = m.vision.seq.readout_vec(h, mask, n)
        self.assertTrue(torch.equal(out_f, out_e))
        self.assertTrue(torch.equal(out_f, out_r))
        self.assertEqual(tuple(h.shape), (b["ids"].shape[0], 8, m.cfg.vision_out))
        self.assertTrue(torch.equal(mask, b["vision_mask"].bool()))

    def test_xattn_mask_semantics(self):
        """key 掩码真的屏蔽 padding 图；整行无图 / 无 plan 时前向与反向都有限（不出现 NaN 梯度）。"""
        m = self.model(plan_xattn=True)
        b = self.batch()
        m.eval()
        B = b["ids"].shape[0]
        h = torch.randn(B, 8, m.cfg.vision_out)
        tok_mask = torch.zeros(B, 8, dtype=torch.bool)
        tok_mask[:, :3] = True
        plan = b["plan_sent"]
        plan_mask = b["plan_sent_mask"].bool()
        with torch.no_grad():
            o1 = m.plan_xattn(plan, plan_mask, h, tok_mask)
            h2 = h.clone()
            h2[:, 3:] = torch.randn_like(h2[:, 3:]) * 100.0      # 被 mask 的槽位换成完全不同的值
            o2 = m.plan_xattn(plan, plan_mask, h2, tok_mask)
            h3 = h.clone()
            h3[:, :3] = torch.nan                                # 有效槽位置 NaN → 必须传播出来（掩码没搞反）
            o3 = m.plan_xattn(plan, plan_mask, h3, tok_mask)
        self.assertTrue(torch.equal(o1, o2), "被 mask 的图槽位参与了计算")
        self.assertFalse(torch.isfinite(o3).all())

        for name, tm, pm in (("no_vision", torch.zeros_like(tok_mask), plan_mask),
                             ("no_plan", tok_mask, torch.zeros_like(plan_mask)),
                             ("none", torch.zeros_like(tok_mask), torch.zeros_like(plan_mask))):
            with self.subTest(case=name):
                hh = h.clone().requires_grad_(True)
                pp = plan.clone().requires_grad_(True)
                o = m.plan_xattn(pp, pm, hh, tm)
                self.assertTrue(torch.isfinite(o).all())
                o.sum().backward()
                self.assertTrue(torch.isfinite(hh.grad).all())
                self.assertTrue(torch.isfinite(pp.grad).all())

    def test_plan_content_reaches_scores(self):
        """plan 内容 / 图像内容被换掉，分数都会变（cross-attn 这一路真的接进了 MLP）。"""
        m = self.model(plan_xattn=True)
        m.eval()
        b = self.batch()
        with torch.no_grad():
            s0 = m.score_units(b)
            b2 = dict(b)
            b2["plan_sent"] = b["plan_sent"] + 0.5 * torch.randn_like(b["plan_sent"])
            s1 = m.score_units(b2)
            b3 = dict(b)
            b3["vision"] = b["vision"] + 0.5 * torch.randn_like(b["vision"])
            s2 = m.score_units(b3)
        self.assertFalse(torch.allclose(s0, s1))
        self.assertFalse(torch.allclose(s0, s2))


class TestGateAndDropout(FusionBase, unittest.TestCase):

    def test_gate_identity_and_determinism(self):
        """门控初始 2·sigmoid(0)=1.0：state_dict 与无门控模型逐张量相同，eval 输出逐位相同且确定。"""
        m_off = self.model()
        m_on = self.model(gate=True)          # BranchGates 用 zeros 初始化，不消耗 RNG
        self.assertEqual(m_on.fused_dim, m_off.fused_dim)
        sd_off, sd_on = m_off.state_dict(), m_on.state_dict()
        self.assertEqual(sorted(set(sd_on) - set(sd_off)),
                         sorted("gates.logit." + k for k in m_on.gates.logit.keys()))
        for k, v in sd_off.items():
            self.assertTrue(torch.equal(v, sd_on[k]), k)
        for n in m_on.gates.names:
            self.assertEqual(float(m_on.gates.scale(n)), 1.0)
        b = self.batch()
        m_off.eval(), m_on.eval()
        with torch.no_grad():
            s_off, s_on = m_off.score_units(b), m_on.score_units(b)
            self.assertTrue(torch.equal(s_off, s_on))
            self.assertTrue(torch.equal(s_on, m_on.score_units(b)))
            m_on.gates.logit["struct"].fill_(-6.0)               # 门调小 → 该分支几乎关掉，分数改变
            self.assertFalse(torch.allclose(s_off, m_on.score_units(b)))

    def test_dropout_eval_identity(self):
        """modality_dropout 在 eval 下恒等；训练期确实改变输出（同 seed 的 state_dict 与不开时相同）。"""
        det = dict(dropout=0.0, vision_dropout=0.0, attn_dropout=0.0, drop_path=0.0)
        m0 = self.model(**det)
        m1 = self.model(modality_dropout=0.15, **det)
        for k, v in m0.state_dict().items():
            self.assertTrue(torch.equal(v, m1.state_dict()[k]), k)
        b = self.batch()
        m0.eval(), m1.eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(m0.score_units(b), m1.score_units(b)))
        m0.train(), m1.train()
        with torch.no_grad():
            s0 = [m0.score_units(b) for _ in range(8)]
            s1 = [m1.score_units(b) for _ in range(8)]
        self.assertTrue(all(torch.equal(s0[0], s) for s in s0), "训练期无 dropout 时不应有随机性")
        self.assertFalse(all(torch.equal(s1[0], s) for s in s1), "训练期 dropout 应带来样本级随机性")
        self.assertFalse(torch.allclose(s0[0], s1[0]))

    def test_dropout_zeroes_exactly_one_modality(self):
        """p=0.5：每个样本恰好一个模态的整块表示为 0（plan 三路一起丢 / vision 丢），不会两个都丢。"""
        m = self.model(modality_dropout=0.5, plan_xattn=True)
        m.train()
        b = self.batch()
        named = dict(m.branch_vectors(b))
        fused = dict(m.apply_fusion(list(named.items()), b))
        plan_zero = torch.stack([(fused[k].abs().sum(1) == 0) for k in ("plan_sent", "plan_xattn", "plan_tok")], 1).all(1)
        vis_zero = fused["vision"].abs().sum(1) == 0
        self.assertTrue((plan_zero ^ vis_zero).all())
        self.assertTrue(plan_zero.any() and vis_zero.any())
        m.modality_dropout = 0.0                      # 关掉 → 原样返回
        fused2 = dict(m.apply_fusion(list(named.items()), b))
        for k in named:
            self.assertTrue(torch.equal(fused2[k], named[k]))

    def test_modality_drop_keep(self):
        """keep 掩码语义：p 是**每个模态各自**的丢弃概率（P(全留)=1-2p，p ∈ [0, 0.5]）。

        - 三段划分的**经验频率**在 2e4 样本上回到名义值（±2% 绝对误差）；
        - 同一 generator 复现、p=0 不消耗 RNG、越界报错。
        """
        n = 20000
        kv, kp = FUS.modality_drop_keep(n, 0.0, "cpu", generator=torch.Generator().manual_seed(7))
        self.assertTrue((kv == 1).all() and (kp == 1).all())
        self.assertTrue((kv.dtype == torch.float32 and kp.dtype == torch.float32))
        # p=0 不消耗 RNG：同一 generator 后续抽到的数与全新 generator 相同
        g, g2 = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
        FUS.modality_drop_keep(n, 0.0, "cpu", generator=g)
        self.assertTrue(torch.equal(torch.rand(8, generator=g), torch.rand(8, generator=g2)))

        kv, kp = FUS.modality_drop_keep(n, 0.5, "cpu", generator=torch.Generator().manual_seed(7))
        self.assertTrue(((kv == 0) ^ (kp == 0)).all(), "p=0.5 时每个样本必须恰好丢一个模态")

        kv, kp = FUS.modality_drop_keep(n, 0.15, "cpu", generator=torch.Generator().manual_seed(7))
        self.assertFalse(((kv == 0) & (kp == 0)).any(), "两个模态不能同时被丢")
        self.assertAlmostEqual(float((kv == 0).float().mean()), 0.15, delta=0.02)   # P(丢 vision) = p
        self.assertAlmostEqual(float((kp == 0).float().mean()), 0.15, delta=0.02)   # P(丢 plan)   = p
        self.assertAlmostEqual(float(((kv == 1) & (kp == 1)).float().mean()), 0.70, delta=0.02)
        kv2, kp2 = FUS.modality_drop_keep(n, 0.15, "cpu", generator=torch.Generator().manual_seed(7))
        self.assertTrue(torch.equal(kv, kv2) and torch.equal(kp, kp2), "同一 generator 必须可复现")
        for bad in (-0.1, 0.6, 1.5):
            with self.assertRaises(ValueError):
                FUS.modality_drop_keep(4, bad, "cpu")


class TestConfigSurface(FusionBase, unittest.TestCase):

    def test_config_rejects_bad_combos(self):
        """非法组合在 V5Config 阶段报错：xattn 需要 dual + both 臂 + 句子级 plan；modality_dropout ∈ [0, 0.5]。"""
        D = self.data()
        with self.assertRaises(ValueError):
            dataclasses.replace(D.cfg, plan_xattn=True)                        # 合成默认 pool
        with self.assertRaises(ValueError):
            dataclasses.replace(D.cfg, vision_mode="dual", plan_xattn=True, inputs="plan")
        with self.assertRaises(ValueError):
            dataclasses.replace(D.cfg, vision_mode="dual", plan_xattn=True, text="A")   # 没有句子级 plan
        with self.assertRaises(ValueError):
            dataclasses.replace(D.cfg, modality_dropout=0.6)                   # p 是每模态各自的概率 → 上界 0.5
        with self.assertRaises(ValueError):
            dataclasses.replace(D.cfg, modality_dropout=-0.1)
        ok = dataclasses.replace(D.cfg, vision_mode="dual", plan_xattn=True, gate=True, modality_dropout=0.5)
        self.assertEqual((ok.plan_xattn, ok.gate, ok.modality_dropout), (True, True, 0.5))

    def test_img_variant_rejects_fusion_switches(self):
        """冒烟守卫：`CTRRewardModelV5Img` 对任一开关为真必须 NotImplementedError（不能静默跑假结果）。"""
        from code.reward.ctr.model import ctr_rm_v5_img as MI
        D = self.data()
        for cfg in (dataclasses.replace(D.cfg, modality_dropout=0.15),
                    dataclasses.replace(D.cfg, gate=True),
                    dataclasses.replace(D.cfg, vision_mode="dual", plan_xattn=True)):
            with self.assertRaisesRegex(NotImplementedError, "只在父类 CTRRewardModelV5 支持"):
                MI.CTRRewardModelV5Img(cfg, tok_table=D.tok_table)

    def test_config_roundtrip_and_old_dict(self):
        """to_dict/from_dict 保留开关；没有这三个字段的旧 dict 按全关复原。"""
        D = self.data()
        cfg = dataclasses.replace(D.cfg, vision_mode="dual", plan_xattn=True, gate=True, modality_dropout=0.15)
        self.assertEqual(DS.V5Config.from_dict(cfg.to_dict()), cfg)
        old = {k: v for k, v in D.cfg.to_dict().items()
               if k not in ("modality_dropout", "plan_xattn", "gate")}
        got = DS.V5Config.from_dict(old)
        self.assertEqual((got.modality_dropout, got.plan_xattn, got.gate), (0.0, False, False))

    def test_cli_and_yaml_keys(self):
        """CLI 默认全关；yaml 的 model 段键名（modality_dropout / plan_xattn / gate）能改到 argparse 默认值。"""
        from code.reward.ctr.train import train_ctr_rm_v5 as TV
        ap = TV.build_parser()
        subs = [p for act in ap._actions if isinstance(act, argparse._SubParsersAction) for p in act.choices.values()]

        def parse(argv):
            pre = ap.parse_known_args(argv)[0]
            cfg = TV.load_train_config(pre.config) if pre.config else {}
            apply_config(cfg, ap, *subs, source=pre.config or "")
            return ap.parse_args(argv)

        a = parse(["train"])
        self.assertEqual((a.modality_dropout, a.plan_xattn, a.gate), (0.0, False, False))
        a = parse(["train", "--modality-dropout", "0.15", "--plan-xattn", "--gate"])
        self.assertEqual((a.modality_dropout, a.plan_xattn, a.gate), (0.15, True, True))
        yml = os.path.join(self.S["data_dir"], "fusion.yaml")
        with open(yml, "w", encoding="utf-8") as f:
            f.write("dataset:\n  inputs: [both]\nmodel:\n  text: B\n  modality_dropout: 0.15\n"
                    "  plan_xattn: true\n  gate: true\n")
        a = parse(["--config", yml, "train"])
        self.assertEqual((a.modality_dropout, a.plan_xattn, a.gate, a.text), (0.15, True, True, "B"))
        a = parse(["--config", yml, "train", "--gate"])       # 命令行给了就覆盖 yaml
        self.assertTrue(a.gate)


if __name__ == "__main__":
    unittest.main(verbosity=2)