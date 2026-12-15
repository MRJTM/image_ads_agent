#!/usr/bin/env python3
"""归因特征（attr）单变量消融的单元测试（纯逻辑，不读真实数据、不训练）。

覆盖：
  - `--attr none` 时 build_net 与旧实现逐位相同（参数量、固定 seed 下的 state_dict）；
  - attr 开启时 struct 线性层宽度 = 88 + 173，参数增量 = 173×128，前向有限；
  - features.npz 契约：aweme 唯一（无扇出）、mask=0 行必须全 0（缺失不得零填后当有效值）；
  - 按 unit 取 attr：一个 aweme 对应多个 unit 时属性相同，missing 计数正确；
  - struct_input：attr_dim=0 走 d.struct，attr_dim>0 走 d.struct_aug。

  .venv/bin/python code/reward/ctr/tests/test_attr.py
"""
import os
import sys
import tempfile
import types
import unittest

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.model import ctr_rm_v4 as V4  # noqa: E402
from code.reward.ctr.model import ctr_rm_v1 as MD  # noqa: E402
from code.reward.ctr.data.dataset import STRUCT_DIM  # noqa: E402


def _stub(dim=768, attr_dim=0):
    d = types.SimpleNamespace(dim=dim, attr_dim=attr_dim)
    d.struct = torch.randn(5, STRUCT_DIM)
    if attr_dim:
        d.struct_aug = torch.cat([d.struct, torch.randn(5, attr_dim) * 0.1], dim=1)
    return d


class AttrTest(unittest.TestCase):
    def test_none_is_bit_identical(self):
        """--attr none：参数名、参数量、固定 seed 下的初值都与旧构造完全一致。"""
        d = _stub(attr_dim=0)          # 先建 stub（会消耗 RNG），再固定 seed 构造
        torch.manual_seed(1234)
        net_new = V4.build_net("I1", d, dropout=0.3)
        torch.manual_seed(1234)
        net_old = MD.CTRRewardModelV1(struct_dim=STRUCT_DIM, vision_dim=768, text_dim=768,
                                   vision_arch="pool", fusion="concat", adapter=False,
                                   use_ocr=True, ocr_in_dim=512, ocr_out=128, ocr_arch="pool",
                                   use_missing=False)
        a, b = net_new.state_dict(), net_old.state_dict()
        self.assertEqual(sorted(a), sorted(b))
        self.assertEqual(sum(p.numel() for p in net_new.parameters()),
                         sum(p.numel() for p in net_old.parameters()))
        for k in a:
            self.assertTrue(torch.equal(a[k], b[k]), k)
        self.assertEqual(net_new.struct_proj.in_features, STRUCT_DIM)

        # 固定 seed、固定 batch：初始 pairwise BT loss 也必须逐位相同（保护基线可比性）
        torch.manual_seed(7)
        n = 4
        args = (torch.randn(n, 8, 768), torch.ones(n, 8, dtype=torch.bool),
                torch.randn(n, 768), torch.randn(n, 768), d.struct[:n])
        kw = dict(ocr=torch.randn(n, 8, 512), ocr_mask=torch.ones(n, 8, dtype=torch.bool))
        for net in (net_new, net_old):
            net.eval()
        with torch.no_grad():
            z1 = net_new.score(*args, **kw)
            z2 = net_old.score(*args, **kw)
            l1 = V4.bt_bce(z1[:2], z1[2:], torch.tensor([1.0, 0.0]),
                           torch.zeros(2), torch.ones(2))
            l2 = V4.bt_bce(z2[:2], z2[2:], torch.tensor([1.0, 0.0]),
                           torch.zeros(2), torch.ones(2))
        self.assertTrue(torch.equal(z1, z2))
        self.assertTrue(torch.equal(l1, l2))

    def test_attr_width_and_params(self):
        d = _stub(attr_dim=V4.ATTR_DIM)
        net = V4.build_net("I1", d, dropout=0.3)
        self.assertEqual(net.struct_proj.in_features, STRUCT_DIM + 173)
        self.assertEqual(sum(p.numel() for p in net.parameters()), 848515 + 173 * 128)
        # 前向：struct 流吃 261 维，输出有限
        n = 4
        out = net.score(torch.randn(n, 8, 768), torch.ones(n, 8, dtype=torch.bool),
                        torch.randn(n, 768), torch.randn(n, 768), d.struct_aug[:n],
                        ocr=torch.randn(n, 8, 512), ocr_mask=torch.ones(n, 8, dtype=torch.bool))
        self.assertEqual(tuple(out.shape), (n,))
        self.assertTrue(torch.isfinite(out).all())

    def test_struct_input_switch(self):
        u = torch.arange(3)
        d0 = _stub(attr_dim=0)
        self.assertTrue(torch.equal(V4.struct_input(d0, u), d0.struct[u]))
        self.assertEqual(V4.struct_input(d0, u).shape[1], STRUCT_DIM)
        d1 = _stub(attr_dim=V4.ATTR_DIM)
        self.assertTrue(torch.equal(V4.struct_input(d1, u), d1.struct_aug[u]))
        self.assertEqual(V4.struct_input(d1, u).shape[1], STRUCT_DIM + 173)

    def test_features_contract(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "features.npz")
            X = np.zeros((3, V4.ATTR_D), np.float32)
            X[0, 0] = 1.0
            X[1, 3] = 1.0
            mask = np.zeros((3, V4.ATTR_M), np.uint8)
            mask[0] = 1
            mask[1] = 1
            # 第 3 行 = failed：mask 全 0、X/truncated 全 0
            np.savez(p, X=X, mask=mask, truncated=np.array([0, 1, 0], np.uint8),
                     aweme=np.array(["a0", "a1", "a2"], dtype="<U2"))
            Xo, mo, to, ao, uo = V4.read_attr_arrays(p)
            self.assertEqual(uo.tolist(), [True, True, False])
            # 按 unit 取：a0 出现两次 → 同一行；a2 是 failed → missing=1
            Xu, mu, tu, rows, meta = V4.attr_for_units(p, ["a0", "a0", "a1", "a2"])
            self.assertEqual(rows.tolist(), [0, 0, 1, 2])
            self.assertEqual(meta["n_units"], 4)
            self.assertEqual(meta["n_units_missing"], 1)
            self.assertEqual(Xu.shape[1], V4.ATTR_D)
            # 重复 aweme → 必须报错（join 会扇出）
            np.savez(p, X=X, mask=mask, truncated=np.array([0, 1, 0], np.uint8),
                     aweme=np.array(["a0", "a0", "a2"], dtype="<U2"))
            with self.assertRaises(AssertionError):
                V4.read_attr_arrays(p)
            # mask=0 但 X 非 0 → 必须报错（不得零填后当有效值）
            badX = X.copy()
            badX[2, 0] = 1.0
            np.savez(p, X=badX, mask=mask, truncated=np.array([0, 1, 0], np.uint8),
                     aweme=np.array(["a0", "a1", "a2"], dtype="<U2"))
            with self.assertRaises(AssertionError):
                V4.read_attr_arrays(p)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    r = unittest.TextTestRunner(verbosity=2).run(suite)
    print(f"ATTR_TESTS_{'OK' if r.wasSuccessful() else 'FAILED'} ran={r.testsRun} "
          f"failures={len(r.failures)} errors={len(r.errors)}")
    sys.exit(0 if r.wasSuccessful() else 1)