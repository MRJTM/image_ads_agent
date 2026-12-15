#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""图像侧结构变体（`ctr_rm_v5_img` / `dataset_v5_img`）单测：只跑 CPU + 合成数据。

覆盖：
  1. 10 种 vision_mode 各 20 步 smoke：输出形状、loss 有限、梯度有限且非全零、整行无图不产生 NaN；
  2. `vision_mode="pool"` 与父类 `CTRRewardModelV5` 在**同 seed 下参数集合 + 初始化逐位一致**、前向逐位一致；
  3. v2/v3/patchcat 默认只吃前 4 张图：第 5–8 槽 patch 填随机值 vs 填 0（mask 都 False）输出完全相同；
     `patch_nimg=8` 时 v2 真的读到第 5–8 槽（改第 6 槽输出必须变）；
  4. 各模式视觉分支参数量上限（clip 768 / siglip 1152 / qwen 2048）：v1 ≤ 0.7M，v2/v3 ≤ 0.8M；
     `pool_big` 与 v1 的总可训参数相差 ≤5%（容量对照的前提）；
  5. `ImgV5Data`：追加键的形状 / mask 语义、5–8 槽恒 0 且 False、patch npz 缺失时降级不报错、
     SigLIP / Qwen3-VL pooled 切换；
  6. 固化：定案结构 `dual` 与实验期 `v1_nopos` 逐位一致、默认值（encoder=siglip384 / vision_mode=dual）、
     定案 yaml 可被 `--config` 读取、默认特征路径存在。

跑法：`python3 code/reward/ctr/tests/test_v5_img.py`（或 `python3 -m unittest code.reward.ctr.tests.test_v5_img -v`）。
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from code.reward.ctr.data.dataset_v5 import V5Config, structure_table  # noqa: E402
from code.reward.ctr.data.dataset_v5_img import ImgV5Data, PatchStore  # noqa: E402
from code.reward.ctr.model.ctr_rm_v5 import CTRRewardModelV5, pairwise_bce  # noqa: E402
from code.reward.ctr.model.ctr_rm_v5_img import (  # noqa: E402
    CTRRewardModelV5Img, ImgV5Config,
)
from code.reward.ctr.tests import v5_synth as SY  # noqa: E402
from code.reward.ctr.tests.v5_synth import DIMS, make_data, make_synth  # noqa: E402

MODES = ("dual", "pool", "pool_cnt", "pool_big", "v1", "v1_nocnt", "v1_nopos", "v1_flat", "v2", "v3", "patchcat")
ABLATIONS = ("pool_cnt", "v1_nocnt", "v1_nopos", "v1_flat")
ID_FIELDS = ("aweme", "campaign_id")


def make_cfg(vision_dim=32, inputs="both", text="B", vision_out=256, mode="v1", **kw):
    """小尺寸 ImgV5Config（单测求快；参数上限测试另用默认 768/1152 与 256 输出）。"""
    base = dict(inputs=inputs, text=text, id_fields=ID_FIELDS, id_cards={"aweme": 20, "campaign_id": 10},
                id_dims={"aweme": 4, "campaign_id": 3}, vision_dim=int(vision_dim), plan_dim=8, title_dim=12,
                sent_out=8, emb_dim=8, vision_out=int(vision_out), tok_out=8, dropout=0.1,
                vision_mode=mode)
    base.update(kw)
    return ImgV5Config.from_dict(base)


def make_batch(B=4, vision_dim=32, n_slot=8, all_false_row=True, patch=True, patch_slots=4, seed=0, **cfg_kw):
    """合成 unit_batch：第 0 行单图、第 1 行三图、第 2 行五图、（可选）末行整行无图。"""
    g = torch.Generator().manual_seed(seed)
    vm = torch.zeros(B, n_slot, dtype=torch.bool)
    counts = torch.ones(B, dtype=torch.long)
    for i in range(B):
        counts[i] = 1 + (i % 3)
    if all_false_row and B >= 3:
        counts[-1] = 0
    for i in range(B):
        vm[i, : int(counts[i])] = True
    b = {"ids": torch.stack([torch.randint(0, 20, (B,), generator=g), torch.randint(0, 10, (B,), generator=g)], 1),
         "n_img": (counts.float() / float(n_slot)).unsqueeze(1),
         "vision": torch.randn(B, n_slot, vision_dim, generator=g),
         "vision_mask": vm,
         "vision_slot": torch.arange(n_slot).unsqueeze(0).expand(B, -1).clone(),
         "title": torch.randn(B, 12, generator=g)}
    if cfg_kw.get("text", "B") in ("A+B", "B", "C+B"):
        b["plan_sent"] = torch.randn(B, 5, 8, generator=g)
        b["plan_sent_mask"] = torch.rand(B, 5, generator=g) > 0.3
        b["plan_sent_mask"][0] = False
    if patch:
        p = torch.randn(B, n_slot, 16, vision_dim, generator=g)
        pm = torch.zeros(B, n_slot, dtype=torch.bool)
        pm[:, :patch_slots] = vm[:, :patch_slots]
        p[:, patch_slots:] = 0.0
        b["vision_patch"] = p
        b["vision_patch_mask"] = pm
    return b


class Base(unittest.TestCase):
    """公共构造：固定 torch 线程与种子，失败信息里带 mode。"""

    def setUp(self):
        torch.manual_seed(0)
        self.dev = torch.device("cpu")


# ------------------------------------------------------------------ 1. 20 步 smoke
class TestSmoke20Steps(Base):
    """4 种模式各跑 20 步 AdamW：loss / 梯度有限，输出形状正确，整行无图不产生 NaN。"""

    def test_smoke_all_modes(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                torch.manual_seed(0)
                cfg = make_cfg(vision_dim=32, mode=mode)
                model = CTRRewardModelV5Img(cfg, vision_mode=mode).to(self.dev)
                opt = torch.optim.AdamW(model.trainable_parameters(), lr=1e-3)
                b = make_batch(vision_dim=32, mode=mode)
                b2 = {k: (v.flip(0) if torch.is_tensor(v) and v.dim() > 0 else v) for k, v in b.items()}
                y = torch.tensor([1, 0, 1, 1], dtype=torch.float32)
                for step in range(20):
                    model.train()
                    sa, sb = model(b, b2)
                    self.assertEqual(tuple(sa.shape), (4,), f"{mode}: score shape")
                    self.assertTrue(torch.isfinite(sa).all() and torch.isfinite(sb).all(), f"{mode} step{step}: 分数非有限")
                    loss = pairwise_bce(sa, sb, y)
                    self.assertTrue(torch.isfinite(loss), f"{mode} step{step}: loss 非有限 {loss}")
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    grads = [p.grad for p in model.parameters() if p.grad is not None]
                    self.assertTrue(grads, f"{mode}: 没有任何梯度")
                    self.assertTrue(all(torch.isfinite(g).all() for g in grads), f"{mode} step{step}: 梯度非有限")
                    opt.step()
                # 整行无图（最后一行）的分数：有限且与别人的值不同也没关系，关键是不能 NaN
                model.eval()
                with torch.no_grad():
                    s = model.score_units(b)
                self.assertTrue(torch.isfinite(s).all(), f"{mode}: eval 分数非有限")
                n_grad = sum(1 for p in model.parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0)
                self.assertGreater(n_grad, 0, f"{mode}: 梯度恒零")


# ------------------------------------------------------------------ 2. pool 逐位一致
class TestPoolParity(Base):
    """pool 模式必须与父类同 seed 参数/初始化/前向逐位一致（不是「数值接近」）。"""

    def test_state_dict_and_forward_bitwise_equal(self):
        for inputs, text in (("img", "B"), ("both", "B")):
            with self.subTest(inputs=inputs):
                cfg = make_cfg(vision_dim=32, inputs=inputs, text=text)
                torch.manual_seed(123)
                parent = CTRRewardModelV5(cfg)
                torch.manual_seed(123)
                variant = CTRRewardModelV5Img(cfg, vision_mode="pool")
                sp, sv = parent.state_dict(), variant.state_dict()
                self.assertEqual(set(sp), set(sv), "pool 模式 state_dict 键集合不同")
                for k in sp:
                    self.assertTrue(torch.equal(sp[k], sv[k]), f"pool 模式初始化不一致：{k}")
                self.assertEqual(sum(p.numel() for p in parent.parameters()),
                                 sum(p.numel() for p in variant.parameters()))
                b = make_batch(vision_dim=32, text=text)
                parent.eval()
                variant.eval()
                with torch.no_grad():
                    self.assertTrue(torch.equal(parent.score_units(b), variant.score_units(b)), "pool 前向不逐位一致")


# ------------------------------------------------------------------ 3. 只吃前 4 张图
class TestPatchSlots(Base):
    """v2/v3 只读前 4 张图的 patch：5–8 槽无论是随机值还是 0（mask=False）都不能影响输出。"""

    def test_v2_v3_invariant_to_slots_5_8(self):
        for mode in ("v2", "v3", "patchcat"):
            with self.subTest(mode=mode):
                torch.manual_seed(0)
                cfg = make_cfg(vision_dim=32, mode=mode)
                model = CTRRewardModelV5Img(cfg, vision_mode=mode).eval()
                if mode == "v3":
                    # v3 的 cross-attn 是零初始化 Flamingo 门控：初始 alpha=0 时 patch 对输出没有贡献是**设计**
                    # （保证从纯 global 起点平滑接入）。要让「patch 被接上」可测，先打开门控。
                    model.vision_x.alpha_attn.data.fill_(0.5)
                b = make_batch(vision_dim=32, patch_slots=4, seed=1)
                b_rand = {k: v.clone() if torch.is_tensor(v) else v for k, v in b.items()}
                b_rand["vision_patch"][:, 4:] = torch.randn_like(b_rand["vision_patch"][:, 4:]) * 100
                b_rand["vision_patch_mask"][:, 4:] = False
                with torch.no_grad():
                    s0 = model.score_units(b)
                    s1 = model.score_units(b_rand)
                self.assertTrue(torch.equal(s0, s1), f"{mode}: 第 5–8 槽 patch 影响了输出（必须只吃前 4 张图）")
                # 把前 4 槽 patch 全置零 + mask False，输出必须变化（证明 patch 真的被用了）
                b_np = {k: v.clone() if torch.is_tensor(v) else v for k, v in b.items()}
                b_np["vision_patch"][:, :4] = 0
                b_np["vision_patch_mask"][:, :4] = False
                with torch.no_grad():
                    s2 = model.score_units(b_np)
                self.assertFalse(torch.equal(s0, s2), f"{mode}: 关掉所有 patch 后输出不变，patch 分支没接上")

    def test_all_false_mask_no_nan(self):
        """整行无图 + patch 全 False：前向 / 反向都不能出现 NaN（softmax(-inf) 的老坑）。"""
        for mode in ("v1", "v2", "v3", "patchcat"):
            with self.subTest(mode=mode):
                torch.manual_seed(0)
                cfg = make_cfg(vision_dim=32, mode=mode)
                model = CTRRewardModelV5Img(cfg, vision_mode=mode)
                b = make_batch(vision_dim=32, all_false_row=True)
                b["vision_mask"][:] = False
                b["vision_patch_mask"][:] = False
                b["vision_patch"][:] = 0
                b["n_img"][:] = 0
                s = model.score_units(b)
                self.assertTrue(torch.isfinite(s).all(), f"{mode}: 全 mask 行产生 NaN")
                s.sum().backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None),
                                f"{mode}: 全 mask 行反向产生 NaN 梯度")


# ------------------------------------------------------------------ 3c. patch_nimg=8
class TestPatchNimg8(Base):
    """`patch_nimg=8`：v2 必须真的读到第 5–8 槽；默认 4 时同一改动不能影响输出。v3 拒绝 8。"""

    def _full_batch(self, seed=3):
        b = make_batch(B=2, vision_dim=32, patch_slots=8, seed=seed)
        b["vision_mask"][:] = True
        b["vision_patch_mask"][:] = True
        b["n_img"][:] = 1.0
        return b

    def test_v2_patch_nimg8(self):
        for patch_nimg, should_change in ((4, False), (8, True)):
            with self.subTest(patch_nimg=patch_nimg):
                torch.manual_seed(0)
                cfg = make_cfg(vision_dim=32, mode="v2", patch_nimg=patch_nimg)
                m = CTRRewardModelV5Img(cfg, vision_mode="v2").eval()
                b = self._full_batch()
                b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
                b2["vision_patch"][:, 6] += 3.0
                with torch.no_grad():
                    s0, s1 = m.score_units(b), m.score_units(b2)
                self.assertEqual(torch.equal(s0, s1), not should_change,
                                 f"patch_nimg={patch_nimg}: 第 6 槽 patch 是否影响输出不对")

    def test_patchcat_patch_nimg8(self):
        """patchcat 也要能吃到第 5–8 槽：p8 时改第 6 槽 patch 必须改输出，默认 4 时必须逐位不变。"""
        for patch_nimg, should_change in ((4, False), (8, True)):
            with self.subTest(patch_nimg=patch_nimg):
                torch.manual_seed(0)
                cfg = make_cfg(vision_dim=32, mode="patchcat", patch_nimg=patch_nimg)
                m = CTRRewardModelV5Img(cfg, vision_mode="patchcat").eval()
                b = self._full_batch()
                b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
                b2["vision_patch"][:, 6] += 3.0
                with torch.no_grad():
                    s0, s1 = m.score_units(b), m.score_units(b2)
                self.assertEqual(torch.equal(s0, s1), not should_change,
                                 f"patchcat patch_nimg={patch_nimg}: 第 6 槽 patch 是否影响输出不对")

    def test_v3_rejects_patch_nimg8(self):
        cfg = make_cfg(vision_dim=32, mode="v3", patch_nimg=8)
        with self.assertRaises(ValueError):
            CTRRewardModelV5Img(cfg, vision_mode="v3")


# ------------------------------------------------------------------ 3b. 消融语义
class TestAblationSemantics(Base):
    """消融必须真的断开对应通道：改 `n_img` 时只有带张数通道的 mode 输出会变。"""

    def test_cnt_channel(self):
        """只看视觉分支：改 `n_img` 时，带张数通道的 mode 输出必须变，`v1_nocnt` 必须逐位不变。"""
        for mode, should_change in (("pool_cnt", True), ("v1", True), ("v1_nocnt", False),
                                    ("v1_nopos", True), ("v1_flat", True)):
            with self.subTest(mode=mode):
                torch.manual_seed(0)
                m = CTRRewardModelV5Img(make_cfg(vision_dim=32, mode=mode), vision_mode=mode).eval()
                b = make_batch(vision_dim=32, mode=mode)
                b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
                # 只改标量 n_img（不影响 pooled 序列与 mask）；视觉分支之外的分支也吃 n_img，所以只比 vision_x
                n = torch.round(b2["n_img"].squeeze(-1) * 8).long()
                b2["n_img"] = (((n + 1) % 9).float() / 8.0).unsqueeze(1)
                with torch.no_grad():
                    s0 = m.vision_x(b)
                    s1 = m.vision_x(b2)
                self.assertEqual(torch.equal(s0, s1), not should_change,
                                 f"{mode}: n_img 变化后视觉分支 {'不应变' if should_change else '应当变'}")

    def test_nopos_drops_pos_params(self):
        """v1_nopos 的 state_dict 里不能有 slot / role；v1 / v1_nocnt / v1_flat 必须有。"""
        for mode, want in (("v1", True), ("v1_nocnt", True), ("v1_nopos", False), ("v1_flat", True)):
            with self.subTest(mode=mode):
                torch.manual_seed(0)
                m = CTRRewardModelV5Img(make_cfg(vision_dim=32, mode=mode), vision_mode=mode)
                keys = set(m.state_dict())
                self.assertEqual(any(k.endswith("vision_x.seq.slot") for k in keys), want,
                                 f"{mode}: slot 参数存在性不对")
                self.assertEqual(any(k.endswith("vision_x.seq.cnt_emb.weight") for k in keys),
                                 mode != "v1_nocnt", f"{mode}: cnt_emb 存在性不对")


# ------------------------------------------------------------------ 4. 参数上限
class TestParamCaps(Base):
    """视觉分支参数上限：v1 ≤ 0.7M；v2 / v3 ≤ 0.8M（clip-L/14 768 与 SigLIP 1152 都测）。"""

    def test_caps(self):
        # 视觉参数上限按输入宽度给出（v2/v3 的输入投影随宽度增长；v1 系只多出 rank-128 瓶颈的 in_dim×128）
        caps = {
            "pool_cnt": {768: 0.55e6, 1152: 0.55e6, 2048: 0.9e6},
            "pool_big": {768: 0.6e6, 1152: 0.75e6, 2048: 1.1e6},
            "v1": {768: 0.7e6, 1152: 0.7e6, 2048: 0.8e6},
            "v1_nocnt": {768: 0.7e6, 1152: 0.7e6, 2048: 0.8e6},
            "v1_nopos": {768: 0.7e6, 1152: 0.7e6, 2048: 0.8e6},
            "v1_flat": {768: 0.7e6, 1152: 0.55e6, 2048: 0.7e6},
            "v2": {768: 0.8e6, 1152: 0.8e6, 2048: 0.9e6},
            "v3": {768: 0.8e6, 1152: 0.6e6, 2048: 0.85e6},
            # patchcat：2d→d 的直连 Linear 是主开销（d=1152 时约 2.66M），按要求不做低秩瓶颈
            "patchcat": {768: 1.7e6, 1152: 3.2e6, 2048: 9.3e6},
        }
        seen = {}
        for vision_dim, enc in ((768, "clipL14"), (1152, "siglip384"), (2048, "qwen3vlemb2b")):
            for mode, by_dim in caps.items():
                cap = by_dim[vision_dim]
                with self.subTest(mode=mode, encoder=enc):
                    cfg = make_cfg(vision_dim=vision_dim, mode=mode, encoder=enc)
                    m = CTRRewardModelV5Img(cfg, vision_mode=mode)
                    n = m.vision_params()
                    seen[(enc, mode)] = n
                    self.assertGreater(n, 100000, f"{mode}/{enc}: 视觉参数太少（{n}），分支可能没接上")
                    self.assertLessEqual(n, cap, f"{mode}/{enc}: 视觉参数 {n:,} 超上限 {int(cap):,}")
        # v1 在宽输入（1152 / 2048）时走 rank-128 瓶颈：只增加 in_dim×128 的无 bias 投影
        self.assertLessEqual(seen[("siglip384", "v1")], seen[("clipL14", "v1")])
        self.assertEqual(seen[("qwen3vlemb2b", "v1")] - seen[("siglip384", "v1")], (2048 - 1152) * 128)
        self.assertLess(seen[("clipL14", "v2")], seen[("siglip384", "v2")])
        self.assertLess(seen[("siglip384", "v2")], seen[("qwen3vlemb2b", "v2")])
        # 消融的参数量必须**严格**小于对应完整版（proves 通道/结构真的被删掉了，而不是留着不用）
        for enc in ("clipL14", "siglip384"):
            self.assertLess(seen[(enc, "v1_nocnt")], seen[(enc, "v1")], f"{enc}: v1_nocnt 没少参数")
            self.assertLess(seen[(enc, "v1_nopos")], seen[(enc, "v1")], f"{enc}: v1_nopos 没少参数")
            self.assertLess(seen[(enc, "v1_flat")], seen[(enc, "v1")], f"{enc}: v1_flat 没少参数")
        # 差值必须等于对应模块参数量：slot+role=2560、cnt=144（w_out 少 16*d_model 又补回）、
        # flat 读出替换 dual（见 REPORT 的对照表），这里只断言量级合理
        d = seen[("clipL14", "v1")] - seen[("clipL14", "v1_nopos")]
        self.assertEqual(d, 8 * 256 + 2 * 256)
        d = seen[("clipL14", "v1")] - seen[("clipL14", "v1_nocnt")]
        self.assertEqual(d, 9 * 16 + 16 * 256)

    def test_pool_big_capacity_matches_v1(self):
        """容量对照前提：CLIP-768 下 `pool_big` 的总可训参数与 v1 相差 ≤5%。

        id 词表规模按真实数据量级（base ≈ 2.6M）构造——「相差 ≤5%」是**总参数**的约束，
        小词表合成 cfg 会让固定的视觉差值被放大（ratio 0.86），不代表训练时的真实比例。
        """
        totals = {}
        cards = {"aweme": 500000, "campaign_id": 200000}
        for mode in ("pool", "pool_big", "v1"):
            cfg = make_cfg(vision_dim=768, inputs="img", text="B", mode=mode,
                           id_cards=cards, id_dims={"aweme": 4, "campaign_id": 3})
            m = CTRRewardModelV5Img(cfg, vision_mode=mode)
            totals[mode] = int(m.n_params)
        ratio = totals["pool_big"] / float(totals["v1"])
        self.assertGreaterEqual(ratio, 0.95, f"pool_big/v1 参数比 {ratio:.4f} < 0.95（{totals}）")
        self.assertLessEqual(ratio, 1.05, f"pool_big/v1 参数比 {ratio:.4f} > 1.05（{totals}）")
        self.assertLess(totals["pool"], totals["pool_big"], "pool_big 没有比 pool 更大，容量对照无意义")

    def test_pool_matches_structure_table(self):
        """pool 模式的视觉参数量必须等于父类结构表里的 vision 行（同一套公式）。"""
        cfg = make_cfg(vision_dim=768, inputs="both", text="B", mode="pool")
        m = CTRRewardModelV5Img(cfg, vision_mode="pool")
        rows, _ = structure_table(cfg)
        want = [r["params"] for r in rows if r["name"] == "vision"][0]
        self.assertEqual(m.vision_params(), int(want))


# ------------------------------------------------------------------ 5. ImgV5Data
class TestImgV5Data(unittest.TestCase):
    """合成数据上验证追加键 / mask 语义 / 缺失 patch 降级 / SigLIP 切换。"""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="v5_img_synth_")
        cls.S = make_synth(cls.tmp, seed=0, n_camp=6)
        cls.F = os.path.join(cls.S["data_dir"], "feature")
        cls.patch_path = os.path.join(cls.F, "20261211_img_clipL14_patch4", "vision_patch4.npz")
        os.makedirs(os.path.dirname(cls.patch_path), exist_ok=True)
        rng = np.random.default_rng(0)
        d = {}
        for a in cls.S["awemes"]:
            n = 1 + int(rng.integers(3))
            d[a] = rng.normal(0, 1, (n, 16, DIMS["vision"])).astype(np.float16)
        np.savez(cls.patch_path, **d)
        # SigLIP pooled：同一批 aweme，宽度 1152
        cls.siglip_path = os.path.join(cls.F, "20261211_img_siglip384", "vision_emb_siglip384.npz")
        os.makedirs(os.path.dirname(cls.siglip_path), exist_ok=True)
        sv = {a: rng.normal(0, 1, (len(d[a]), 1152)).astype(np.float16) for a in cls.S["awemes"]}
        np.savez(cls.siglip_path, **sv)
        # Qwen3-VL-Embedding-2B pooled：同一批 aweme，宽度 2048
        cls.qwen_path = os.path.join(cls.F, "20261211_img_qwen3vlemb2b", "vision_pooled.npz")
        os.makedirs(os.path.dirname(cls.qwen_path), exist_ok=True)
        qv = {a: rng.normal(0, 1, (len(d[a]), 2048)).astype(np.float16) for a in cls.S["awemes"]}
        np.savez(cls.qwen_path, **qv)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _paths(self, patch=None):
        p = SY.synth_paths(self.S)
        p["patch"] = patch or self.patch_path
        p["vision_siglip"] = self.siglip_path
        p["vision_qwen"] = self.qwen_path
        return p

    def _data(self, mode="v3", encoder="clipL14", **kw):
        kw.setdefault("workers", 1)
        kw.setdefault("qwen_dir", self.S["qwen_dir"])
        kw.setdefault("paths", self._paths())
        kw.setdefault("text_encoder", "auto")       # 合成文本特征是 12-dim，不做 clip 的 768 宽度校验
        return ImgV5Data(data_dir=self.S["data_dir"], split_dir=self.S["split_dir"], inputs="img", text="B",
                         vision_mode=mode, encoder=encoder, **kw)

    def test_keys_and_mask_semantics(self):
        D = self._data("v3").to("cpu")
        self.assertIsInstance(D.cfg, ImgV5Config)
        self.assertEqual(D.cfg.vision_mode, "v3")
        u = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        b = D.unit_batch(u)
        self.assertEqual(tuple(b["vision_slot"].shape), (4, 8))
        self.assertEqual(b["vision_slot"].dtype, torch.int64)
        self.assertTrue(torch.equal(b["vision_slot"][0], torch.arange(8)))
        self.assertEqual(tuple(b["vision_patch"].shape), (4, 8, 16, DIMS["vision"]))
        self.assertEqual(b["vision_patch"].dtype, torch.float32)
        self.assertEqual(tuple(b["vision_patch_mask"].shape), (4, 8))
        self.assertEqual(b["vision_patch_mask"].dtype, torch.bool)
        # 第 5–8 槽必须恒 0 / False
        self.assertFalse(bool(b["vision_patch"][:, 4:].abs().sum() > 0), "第 5–8 槽 patch 不是全 0")
        self.assertFalse(bool(b["vision_patch_mask"][:, 4:].any()), "第 5–8 槽 patch_mask 不是全 False")
        # patch mask 不得超出 pooled mask
        self.assertFalse(bool((b["vision_patch_mask"] & ~b["vision_mask"]).any()), "patch mask 超出了 vision_mask")
        # 每条有图的样本至少有一个有效 patch（合成数据里每 aweme 都有 patch 文件）
        self.assertTrue(bool(b["vision_patch_mask"].any(1).all()))

    def test_missing_patch_degrades(self):
        """patch npz 不存在 → 不报错，全 False / 全 0，v2/v3 前向有限。"""
        D = self._data("v2", paths=self._paths(patch=os.path.join(self.tmp, "nope", "vision_patch4.npz"))).to("cpu")
        b = D.unit_batch(torch.tensor([0, 1, 2], dtype=torch.long))
        self.assertFalse(bool(b["vision_patch"].abs().sum() > 0))
        self.assertFalse(bool(b["vision_patch_mask"].any()))
        st = D.patch_stats()
        self.assertFalse(st["present"])
        m = CTRRewardModelV5Img(D.cfg, vision_mode="v2").eval()
        with torch.no_grad():
            s = m.score_units(b)
        self.assertTrue(torch.isfinite(s).all())

    def test_siglip_swap(self):
        D = self._data("v1", encoder="siglip384", paths=self._paths()).to("cpu")
        self.assertEqual(D.cfg.vision_dim, 1152)
        b = D.unit_batch(torch.tensor([0, 1, 2], dtype=torch.long))
        self.assertEqual(tuple(b["vision"].shape), (3, 8, 1152))
        m = CTRRewardModelV5Img(D.cfg, vision_mode="v1").eval()
        with torch.no_grad():
            self.assertTrue(torch.isfinite(m.score_units(b)).all())

    def test_patch_nimg8_store(self):
        """PatchStore(patch_images=8) 真的把 6 张图都装进来；ImgV5Data 把 patch_nimg 写进 cfg/stats。"""
        rng = np.random.default_rng(3)
        p8 = os.path.join(self.tmp, "patch8.npz")
        np.savez(p8, **{"a": rng.normal(0, 1, (6, 16, 8)).astype(np.float16)})
        st = PatchStore(p8, ["a"], 8, patch_images=8, workers=1)
        patch, mask = st.gather(torch.tensor([0], dtype=torch.long))
        self.assertEqual(tuple(patch.shape), (1, 8, 16, 8))
        self.assertTrue(bool(mask[0, :6].all()), "patch_images=8 时前 6 张图应全部有效")
        self.assertFalse(bool(mask[0, 6:].any()), "第 7–8 槽没有 patch，应为 False")
        D = self._data("v2", patch_nimg=8, patch_path=p8).to("cpu")
        self.assertEqual(D.cfg.patch_nimg, 8)
        self.assertEqual(D.patch.patch_images, 8)
        self.assertEqual(D.patch_stats()["patch_nimg"], 8)

    def test_qwen_swap(self):
        D = self._data("v1_nopos", encoder="qwen3vlemb2b", paths=self._paths()).to("cpu")
        self.assertEqual(D.cfg.vision_dim, 2048)
        self.assertEqual(D.cfg.encoder, "qwen3vlemb2b")
        b = D.unit_batch(torch.tensor([0, 1, 2], dtype=torch.long))
        self.assertEqual(tuple(b["vision"].shape), (3, 8, 2048))
        m = CTRRewardModelV5Img(D.cfg, vision_mode="v1_nopos").eval()
        with torch.no_grad():
            self.assertTrue(torch.isfinite(m.score_units(b)).all())


# ------------------------------------------------------------------ 12. 固化：定案结构 dual + 默认值 / yaml / 路径
class TestOfficialDual(Base):
    """定案结构 `dual` 与固化默认值：改名不能改数值——必须与实验期 `v1_nopos` 逐位一致。"""

    def test_config_defaults_are_dual(self):
        cfg = ImgV5Config()
        self.assertEqual(cfg.vision_mode, "dual", "ImgV5Config 默认模式必须是定案结构 dual")
        self.assertEqual(cfg.encoder, "siglip384", "ImgV5Config 默认 encoder 必须是 siglip384")
        from code.reward.ctr.data.dataset_v5_img import VISION_MODES
        self.assertIn("dual", VISION_MODES)

    def test_dual_is_bitwise_v1_nopos(self):
        torch.manual_seed(0)
        cfg_a = make_cfg(vision_dim=32, mode="v1_nopos")
        m_old = CTRRewardModelV5Img(cfg_a, vision_mode="v1_nopos")
        torch.manual_seed(0)
        cfg_b = make_cfg(vision_dim=32, mode="dual")
        m_new = CTRRewardModelV5Img(cfg_b, vision_mode="dual")
        sd_a, sd_b = m_old.state_dict(), m_new.state_dict()
        self.assertEqual(sorted(sd_a), sorted(sd_b), "dual 与 v1_nopos 的 state_dict 键必须完全相同")
        for k in sd_a:
            self.assertTrue(torch.equal(sd_a[k], sd_b[k]), f"dual 与 v1_nopos 参数不一致：{k}")
        b = make_batch(vision_dim=32, seed=5)
        m_old.eval(); m_new.eval()          # eval：关掉 dropout，否则两次前向的随机 mask 不同
        with torch.no_grad():
            self.assertTrue(torch.equal(m_old.score_units(b), m_new.score_units(b)),
                            "dual 与 v1_nopos 前向必须逐位相同")
        self.assertEqual(m_new.vision_params(), m_old.vision_params())

    def test_dual_shape_finite_and_backward(self):
        torch.manual_seed(0)
        m = CTRRewardModelV5Img(make_cfg(vision_dim=32, mode="dual"), vision_mode="dual")
        b = make_batch(vision_dim=32, seed=2, all_false_row=True)
        s = m.score_units(b)
        self.assertEqual(tuple(s.shape), (b["n_img"].shape[0],))
        self.assertTrue(torch.isfinite(s).all())
        s.sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
        self.assertTrue(any(float(p.grad.abs().sum()) > 0 for p in m.parameters() if p.grad is not None))
        # 整行无图：输出有限（走 empty），反向不产生 NaN
        m2 = CTRRewardModelV5Img(make_cfg(vision_dim=32, mode="dual"), vision_mode="dual")
        b2 = make_batch(vision_dim=32, seed=3)
        b2["vision_mask"][:] = False
        b2["vision_patch_mask"][:] = False
        b2["n_img"][:] = 0
        s2 = m2.score_units(b2)
        self.assertTrue(torch.isfinite(s2).all())
        s2.sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m2.parameters() if p.grad is not None))

    def test_official_yaml_and_cli_defaults(self):
        import yaml
        from code.reward.ctr.train import train_ctr_rm_v5_img as TR
        p = os.path.join(REPO, "code/reward/ctr/model/ctr_rm_v5_img_siglip_dual.yaml")
        self.assertTrue(os.path.isfile(p), p)
        raw = yaml.safe_load(open(p, encoding="utf-8"))
        self.assertEqual(raw["encoder"], "siglip384")
        self.assertEqual(raw["vision_mode"], "dual")
        self.assertTrue(str(raw["vision_siglip_npz"]).endswith("vision_pooled.npz"))
        ap = TR.build_parser()
        TR.apply_yaml_config(ap, ["--config", p, "--seeds", "42"])
        a = ap.parse_args(["--config", p, "--seeds", "42"])
        self.assertEqual((a.encoder, a.vision_mode), ("siglip384", "dual"))
        self.assertEqual((a.inputs, a.text, a.steps, a.eval_every), ("both", "A+B", 9200, 200))
        self.assertEqual(a.seeds, [42], "命令行必须覆盖 yaml 默认值")
        # 不写 --config / --encoder / --vision-mode 时也是定案结构（默认值固化）
        d = TR.build_parser().parse_args([])
        self.assertEqual((d.encoder, d.vision_mode, d.inputs), ("siglip384", "dual", "both"))
        # 未知键必须报错（不能静默忽略）
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write("encoder: siglip384\nnot_a_key: 1\n")
            bad = f.name
        try:
            with self.assertRaises(ValueError):
                TR.apply_yaml_config(TR.build_parser(), ["--config", bad])
        finally:
            os.unlink(bad)

    def test_default_feature_paths_exist(self):
        from code.reward.ctr.data import dataset_v5 as DS
        from code.reward.ctr.data.dataset_v5_img import img_paths
        p = img_paths(DS.DATA, "siglip384")
        self.assertTrue(p["vision_siglip"].endswith("vision_pooled.npz"))
        for k in ("vision_siglip", "patch"):
            self.assertTrue(os.path.isfile(p[k]), f"默认 {k} 特征不存在：{p[k]}")
        for rel in ("base_data/labels_v2_units.csv",):
            f = os.path.join(DS.DATA, rel)
            self.assertTrue(os.path.isfile(f), f)
        for sp in ("train", "val", "test"):
            f = os.path.join(DS.SPLIT_DIR, f"{sp}_pairs.csv")
            self.assertTrue(os.path.isfile(f), f)
        import yaml
        y = yaml.safe_load(open(os.path.join(REPO, "code/reward/ctr/model/ctr_rm_v5_img_siglip_dual.yaml"),
                                encoding="utf-8"))
        self.assertTrue(os.path.isfile(y["vision_siglip_npz"]), "yaml 里的视觉特征路径不存在")
        self.assertTrue(os.path.isfile(os.path.join(y["split_dir"], "val_pairs.csv")))


if __name__ == "__main__":
    unittest.main(verbosity=2)