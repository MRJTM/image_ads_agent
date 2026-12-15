#!/usr/bin/env python3
"""listwise 单因素消融的单测（合成数据，不读真实数据；默认不训练，V4_TEST_REAL_OPT=1 时用真优化器自检）。

覆盖：
  PL 手算   listwise_ce 的 loss / 梯度与手算逐项一致（2 个、3 个样本；两片拼接 + padding 位不产生梯度）；
            float64 gradcheck；片内平移不变；温度；
  纯 PL     bt_coef=0 ⇒ make_list_step 的损失就是 L_list、梯度 = softmax − p（BT 项不泄漏），L_bt 只作诊断；
            bt_coef=0.5 仍是 L_list + 0.5·L_bt（Step 2 已 review 的行为不变）；
  标注      run_listwise 在 bt_coef=0 时 objective="listwise"（修复前写死 "listwise+bt"）；
  可学性    真优化器下，纯 PL 能把一个小线性模型的分数排成目标顺序（REAL_OPT 才跑）；
  两臂配置  臂 A ≡ run_v4_83d.GROUPS["B1"]；臂 B − 臂 A 的差异字段 = {obj} ∪ listwise 旋钮；bt_coef=0、plan_drop=0、
            无 [MISSING]、4000 步、lr/wd/dropout 与 B1 相同；只有臂 B 打中间 checkpoint；
  目标诊断  list_diag：分数处处相等时的 L_list = mean log(片大小)，可降上限 = KL(p‖uniform)；
  中间打分  score_units 不消耗随机数、不改训练态/参数；有无中间打分，末步分数相同（REAL_OPT 才有意义）；
  端到端    train_arms（两臂）+ cmd_eval（冻结替身、frozen-check、臂 A 逐位复现、判据、report）在合成数据上跑通；
  判据      verdict() 的 PASS / SIGNAL / FAIL 边界。

  python3 code/reward/ctr/tests/test_ctr_rm_listwise.py
"""
import contextlib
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

import numpy as np

# tests/ → ctr_plan/ → reward/ → code/ → 仓库根
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
import torch  # noqa: E402
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
CTR_DIR = os.path.join(_REPO_ROOT, "code", "reward", "ctr")
from code.reward.ctr.model import ctr_rm_v4 as V4  # noqa: E402
from code.reward.ctr.train import train_ctr_rm_v4_listwise as L  # noqa: E402
from code.reward.ctr.tests.test_ctr_rm_v4 import (
    DEV, REAL_OPT, build_tiny, groups_of, make_fake_data, noop_opt, tiny_arrays, write_fake_dataset,
)

assert os.path.abspath(V4.__file__).startswith(CTR_DIR + os.sep), V4.__file__
R = L.S                                       # run_v4_83d：评估器 / 组表
ARM_A, ARM_B = L.ARM_A, L.ARM_B
LST = 1.3132616875182228                      # softplus(1)
SIG = 0.7310585786300049                      # σ(1)


def _pl(z, w, sizes, tau=1.0):
    """listwise_ce 跑一步：返回 (loss, grad)。"""
    zt = torch.tensor(z, dtype=torch.float64, requires_grad=True)
    row = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))
    loss = V4.listwise_ce(zt, torch.tensor(w, dtype=torch.float64), row, sizes, tau)
    loss.backward()
    return float(loss), zt.grad.tolist()


def _hand(z, w, sizes):
    """手算参照（只用 math）：片内 p = w / Σw；loss = logsumexp(z) − Σ p·z；∂loss/∂z = softmax(z) − p；
    多片：loss = 各片 CE 的算术平均，梯度再除以片数。"""
    losses, grads, i = [], [], 0
    for n in sizes:
        zz, ww = z[i:i + n], w[i:i + n]
        m = max(zz)
        ex = [math.exp(v - m) for v in zz]
        s = sum(ex)
        q = [e / s for e in ex]
        p = [x / sum(ww) for x in ww]
        losses.append(m + math.log(s) - sum(pi * zi for pi, zi in zip(p, zz)))
        grads += [qi - pi for qi, pi in zip(q, p)]
        i += n
    return sum(losses) / len(sizes), [g / len(sizes) for g in grads]


def _ns(**kw):
    base = dict(seeds=[42, 43, 44], ctrl_seeds=[42], batch=32, plan_emb=None, curve_every=4, steps_override=12,
                split=20261116, out=None, **{k: L.LIST_ARGS[k] for k in L.LIST_KEYS})
    base.update(kw)
    return types.SimpleNamespace(**base)


# =============================================================== PL 手算
class PLHandTest(unittest.TestCase):
    def _check(self, z, w, sizes, loss_ref, grad_ref, places=12):
        loss, grad = _pl(z, w, sizes)
        self.assertAlmostEqual(loss, loss_ref, places=places)
        self.assertEqual(len(grad), len(z))                 # padding 位不占 z 的位置，梯度长度 = Σ sizes
        for got, ref in zip(grad, grad_ref):
            self.assertAlmostEqual(got, ref, places=places)
        lh, gh = _hand(z, w, sizes)                         # 与独立的 math 参照再比一遍
        self.assertAlmostEqual(loss, lh, places=places)
        for got, ref in zip(grad, gh):
            self.assertAlmostEqual(got, ref, places=places)
        return loss, grad

    def test_two_items_hand(self):
        # (a) z 全 0：softmax 均匀 → loss = ln2；梯度 = 1/2 − p = [0.5−0.6, 0.5−0.4]
        self._check([0.0, 0.0], [0.6, 0.4], [2], math.log(2), [-0.1, 0.1])
        # (b) z = [0, 1]，均匀目标：loss = softplus(1) − 0.5；梯度 = σ(1) − 1/2 = ±0.2310585786
        self._check([0.0, 1.0], [1.0, 1.0], [2], LST - 0.5, [0.5 - SIG, SIG - 0.5])
        # (c) z = [0, 1]，目标 [0.6, 0.4]：loss = softplus(1) − 0.4 = 0.9132616875；
        #     梯度 = softmax(z) − p = [σ(−1) − 0.6, σ(1) − 0.4] = [0.4 − σ(1), σ(1) − 0.4] = ∓0.3310585786
        #     （目标大的 item 分数反而低 → 它的梯度为负，把它往上推）
        loss, grad = self._check([0.0, 1.0], [0.6, 0.4], [2], LST - 0.4, [0.4 - SIG, SIG - 0.4])
        self.assertAlmostEqual(loss, 0.9132616875182228, places=12)
        self.assertAlmostEqual(grad[1], 0.3310585786300049, places=12)
        self.assertAlmostEqual(grad[0], -grad[1], places=14)   # 片内梯度和恒为 0

    def test_three_items_hand(self):
        # z = [0.2, −0.3, 0.7]，w = [2, 1, 4] → p = [2/7, 1/7, 4/7]
        loss, grad = self._check([0.2, -0.3, 0.7], [2.0, 1.0, 4.0], [3], 0.9659839563560203,
                                 [0.021481600004212675, 0.04346658036870474, -0.06494818037291739])
        # softmax = exp(z)/Σexp(z) = [0.307196, 0.186324, 0.506481]；减去 p 得上面的梯度
        ex = [math.exp(v) for v in (0.2, -0.3, 0.7)]                     # softmax = exp(z) / Σexp(z)
        self.assertAlmostEqual(grad[0], ex[0] / sum(ex) - 2 / 7, places=12)
        self.assertAlmostEqual(grad[1], ex[1] / sum(ex) - 1 / 7, places=12)
        self.assertAlmostEqual(grad[2], ex[2] / sum(ex) - 4 / 7, places=12)
        self.assertAlmostEqual(sum(grad), 0.0, places=12)

    def test_two_shards_mean_and_padding(self):
        z, w, sizes = [0.0, 1.0, 0.2, -0.3, 0.7], [0.6, 0.4, 2.0, 1.0, 4.0], [2, 3]
        g1 = [0.4 - SIG, SIG - 0.4]                               # = case (c) 的手算梯度
        g2 = [0.021481600004212675, 0.04346658036870474, -0.06494818037291739]   # = 3-item case 的手算梯度
        # 两片各算 CE 再取算术平均（每片等权，与片大小无关）；梯度 = (softmax − p) / 片数
        self._check(z, w, sizes, (LST - 0.4 + 0.9659839563560203) / 2, [g / 2 for g in g1 + g2])
        # 片大小不等时仍然每片等权：把第二片扩到 4 个，第一片的梯度不变
        z4, w4 = z + [1.5], w + [0.5]
        loss4, grad4 = _pl(z4, w4, [2, 4])
        self.assertAlmostEqual(grad4[0], g1[0] / 2, places=12)
        l2, _ = _pl(z4[2:], w4[2:], [4])
        self.assertAlmostEqual(loss4, ((LST - 0.4) + l2) / 2, places=12)

    def test_shift_invariance_and_temperature(self):
        z, w, sizes = [0.2, -0.3, 0.7, 1.0, 0.0], [2.0, 1.0, 4.0, 3.0, 5.0], [3, 2]
        l0, g0 = _pl(z, w, sizes)
        l1, g1 = _pl([v + 5.0 for v in z[:3]] + [v - 3.0 for v in z[3:]], w, sizes)   # 每片各加不同常数
        self.assertAlmostEqual(l0, l1, places=12)
        for x, y in zip(g0, g1):
            self.assertAlmostEqual(x, y, places=12)
        # τ=2：softmax(z/2) 对齐 w^(1/2) 归一后的目标；等价于 τ=1 下用 z/2 和 √w
        lt, gt = _pl([0.0, 1.0], [0.6, 0.4], [2], tau=2.0)
        l2, g2 = _pl([0.0, 0.5], [math.sqrt(0.6), math.sqrt(0.4)], [2])
        self.assertAlmostEqual(lt, 0.7493321127885176, places=12)
        self.assertAlmostEqual(lt, l2, places=12)
        for x, y in zip(gt, g2):                              # dL/dz = (dL/d(z/2)) / 2
            self.assertAlmostEqual(x, y / 2, places=12)

    def test_gradcheck_float64(self):
        sizes = [2, 3, 4]
        row = torch.repeat_interleave(torch.arange(3), torch.tensor(sizes))
        w = torch.tensor([0.6, 0.4, 2.0, 1.0, 4.0, 3.0, 1.0, 1.0, 2.0], dtype=torch.float64)
        z = torch.randn(9, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda v: V4.listwise_ce(v, w, row, sizes), (z,), eps=1e-6, atol=1e-8))


# =============================================================== 纯 PL（bt_coef = 0）
class PurePLTest(unittest.TestCase):
    def setUp(self):
        self.ld = V4.CTRListDataV4(build_tiny(), DEV)      # campaign A：代表 unit 1/2/3/6（rep 0..3），含 2 条 BT pair
        self.ridx = torch.tensor([0, 1, 2, 3], device=DEV)

    def _ref(self, sizes, row, z):
        """只用 listwise_ce 的参照（不经过 make_list_step）。"""
        z2 = torch.tensor(z, device=DEV, requires_grad=True)
        ref = V4.listwise_ce(z2, self.ld.ctr_smooth[self.ridx], row, sizes)
        ref.backward()
        return float(ref), z2.grad

    def test_bt_coef_zero_is_pure_pl(self):
        fn0 = V4.make_list_step(self.ld, bt_coef=0.0, tau=1.0)
        for sizes, row in (([4], torch.zeros(4, dtype=torch.long, device=DEV)),
                           ([2, 2], torch.tensor([0, 0, 1, 1], device=DEV))):
            z = torch.tensor([0.1, 0.4, -0.2, 0.7], device=DEV, requires_grad=True)
            loss, l_list, l_bt = fn0(z, self.ridx, sizes, row, [0])
            self.assertTrue(math.isfinite(float(l_bt)) and float(l_bt) > 0)       # BT 诊断量照常记录
            self.assertEqual(float(loss), float(l_list))                          # 但不进损失
            loss.backward()
            ref_loss, ref_grad = self._ref(sizes, row, [0.1, 0.4, -0.2, 0.7])
            self.assertEqual(float(l_list), ref_loss)
            self.assertTrue(torch.allclose(z.grad, ref_grad, rtol=0, atol=1e-6))   # 梯度 = softmax − p（除以片数）
            self.assertTrue(torch.isfinite(z.grad).all() and float(z.grad.abs().sum()) > 0)

    def test_bt_coef_half_is_unchanged(self):
        fn = V4.make_list_step(self.ld, bt_coef=0.5, tau=1.0)
        z = torch.tensor([0.1, 0.4, -0.2, 0.7], device=DEV, requires_grad=True)
        loss, l_list, l_bt = fn(z, self.ridx, [4], torch.zeros(4, dtype=torch.long, device=DEV), [0])
        self.assertAlmostEqual(float(loss), float(l_list) + 0.5 * float(l_bt), places=6)

    def test_objective_label(self):
        """run_listwise 的标注：bt_coef=0 → objective="listwise" / loss="L_list"；bt_coef=0.5 → "listwise+bt"。"""
        d = make_fake_data("I1", seed=2)
        ld = V4.CTRListDataV4(groups_of(d), d.dev)
        tmp = tempfile.mkdtemp(prefix="v4_lw_label_")
        try:
            for coef, want in ((0.0, "listwise"), (0.5, "listwise+bt")):
                a = _ns(bt_coef=coef)
                rd = os.path.join(tmp, want)
                os.makedirs(rd)
                ns = R.make_namespace(a, L.arm_cfg(a, ARM_B), "I1", d, d.train_idx, d.test_idx, d.test_units)
                with noop_opt():
                    done = V4.run_listwise(ns, d, ld, 42, rd, set())
                st = json.load(open(os.path.join(rd, "settings.json")))
                self.assertEqual(st["objective"], want)
                self.assertEqual(done["objective"], want)
                self.assertEqual(st["loss_formula"], "L_list" if coef == 0 else "L_list + 0.5·L_bt")
                self.assertIn("纯 Plackett-Luce" if coef == 0 else "软权重", st["label"])
                self.assertEqual(st["bt_coef"], coef)
                self.assertEqual((st["use_missing"], st["plan_drop"]), (False, 0.0))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    @unittest.skipUnless(REAL_OPT, "需要真优化器（V4_TEST_REAL_OPT=1）")
    def test_pure_pl_learns_order(self):
        """可分的小问题：线性打分器用纯 PL 训练后，分数顺序 = 目标（平滑 CTR）顺序。"""
        row = torch.zeros(4, dtype=torch.long, device=DEV)
        torch.manual_seed(0)
        X = torch.randn(4, 32, device=DEV)
        lin = torch.nn.Linear(32, 1, bias=False).to(DEV)
        opt = torch.optim.Adam(lin.parameters(), lr=0.05)
        fn = V4.make_list_step(self.ld, bt_coef=0.0, tau=1.0)
        first = None
        for _ in range(300):
            loss, l_list, _ = fn(lin(X).squeeze(1), self.ridx, [4], row, [0])
            opt.zero_grad()
            loss.backward()
            opt.step()
            first = float(l_list) if first is None else first
        z = lin(X).squeeze(1).detach().cpu().numpy()
        target = self.ld.ctr_smooth.cpu().numpy()[self.ridx.cpu().numpy()]
        self.assertLess(float(l_list), first)
        self.assertEqual(np.argsort(z).tolist(), np.argsort(target).tolist())
        self.assertEqual(np.argsort(target).tolist(), [3, 0, 1, 2])       # unit6 < unit1 < unit2 < unit3


# =============================================================== 两臂配置 / 目标诊断 / 判据
class ArmConfigTest(unittest.TestCase):
    def test_single_factor(self):
        a = types.SimpleNamespace()
        ca, cb = L.arm_cfg(a, ARM_A), L.arm_cfg(a, ARM_B)
        self.assertEqual(ca, dict(R.GROUPS["B1"]))                      # 臂 A ≡ B1 组表，逐字段不覆盖
        self.assertEqual((ca["model"], ca["obj"], ca["steps"], ca["lr"], ca["wd"], ca["dropout"],
                          ca["use_missing"], ca["plan_drop"]), ("I1", "pairwise", 4000, 1e-4, 0.1, 0.3, False, 0.0))
        for k in ("model", "steps", "lr", "wd", "dropout", "use_missing", "plan_drop"):
            self.assertEqual(cb[k], ca[k], k)
        diff = L.single_factor_diff(a)
        self.assertEqual(set(diff), {"obj"} | set(R.LIST_DEFAULTS))
        self.assertEqual({k: v[1] for k, v in diff.items()},
                         dict(R.LIST_DEFAULTS, obj="listwise", bt_coef=0.0))   # listwise 旋钮 = Step 2 默认值，只关 bt_coef
        self.assertEqual([v[0] for k, v in diff.items() if k == "obj"], ["pairwise"])
        self.assertEqual(cb["obj"], "listwise")
        self.assertEqual(cb["bt_coef"], 0.0)
        self.assertEqual(cb["plan_drop"], 0.0)
        self.assertEqual(L.curve_steps_of(_ns(curve_every=1000, steps_override=0), ARM_A, 4000), set())
        self.assertEqual(L.curve_steps_of(_ns(curve_every=1000, steps_override=0), ARM_B, 4000), {1000, 2000, 3000})
        self.assertEqual(L.curve_steps_of(_ns(curve_every=0, steps_override=0), ARM_B, 4000), set())
        a2 = _ns(cap=7, a0=2.0, steps_override=0)
        self.assertEqual((L.arm_cfg(a2, ARM_B)["cap"], L.arm_cfg(a2, ARM_B)["a0"]), (7, 2.0))

    def test_list_diag_tiny(self):
        ld = V4.CTRListDataV4(build_tiny(), DEV)
        dg = L.list_diag(ld, cap=12)
        cs = ld.ctr_smooth.cpu().numpy().astype(np.float64)[[0, 1, 2, 3]]   # 片 = campaign A 的 4 个代表
        p = cs / cs.sum()
        self.assertEqual(dg["n_shards_per_epoch"], 1)                   # 只有 campaign A 有 ≥2 个 aweme
        self.assertEqual(dg["mean_shard_size"], 4.0)
        self.assertAlmostEqual(dg["l_list_at_flat_scores"], math.log(4), places=12)
        self.assertAlmostEqual(dg["target_entropy"], float(-(p * np.log(p)).sum()), places=12)
        self.assertAlmostEqual(dg["max_ce_drop_kl"], math.log(4) - float(-(p * np.log(p)).sum()), places=12)
        self.assertAlmostEqual(dg["mean_top_prob"], float(p.max()), places=12)
        t = tiny_arrays()
        a0 = 1.0
        b0 = a0 * (1 - 26 / 2100) / (26 / 2100)                         # 先验 = 训练侧 pooled CTR 26/2100
        self.assertTrue(np.allclose(cs, (t["u_click"][[1, 2, 3, 6]] + a0) / (t["u_show"][[1, 2, 3, 6]] + a0 + b0), rtol=1e-6))

    def test_verdict(self):
        V = L.verdict
        self.assertEqual(V(0.0080, [0.0020, 0.0140]), ("PASS", "Δ ≥ +0.005 且 95% CI 不含 0"))
        self.assertEqual(V(0.0050, [0.0001, 0.0100])[0], "PASS")          # 刚好到门槛
        self.assertEqual(V(0.0030, [0.0010, 0.0049])[0], "SIGNAL")        # 显著但不到门槛
        self.assertEqual(V(0.0030, [-0.0010, 0.0049])[0], "FAIL")         # CI 跨 0
        self.assertEqual(V(0.0080, [-0.0010, 0.0140])[0], "FAIL")         # 到门槛但 CI 跨 0
        self.assertEqual(V(0.0001, [-0.0100, 0.0120])[0], "FAIL")
        self.assertEqual(V(0.0000, [-0.0100, 0.0120])[0], "FAIL")         # Δ = 0
        self.assertEqual(V(-0.0040, [-0.0120, -0.0010])[0], "FAIL")       # 显著为负
        self.assertEqual(V(None, None)[0], "FAIL")


# =============================================================== 中间打分不干扰训练
class CurveNeutralTest(unittest.TestCase):
    def test_score_units_is_rng_and_state_neutral(self):
        d = make_fake_data("I1", seed=3)
        torch.manual_seed(0)
        net = V4.build_net("I1", d, 0.3).to(d.dev)
        net.train()
        before = {k: v.clone() for k, v in net.state_dict().items()}
        cpu_state = torch.get_rng_state().clone()
        cuda_state = torch.cuda.get_rng_state(d.dev).clone() if d.dev.type == "cuda" else None
        sc = V4.score_units(net, d, "I1", d.test_units, d.plan)
        self.assertTrue(net.training)                                   # 训练态被恢复
        self.assertTrue(torch.equal(cpu_state, torch.get_rng_state()))   # 不消耗 CPU 随机数
        if cuda_state is not None:
            self.assertTrue(torch.equal(cuda_state, torch.cuda.get_rng_state(d.dev)))
        for k, v in net.state_dict().items():
            self.assertTrue(torch.equal(before[k], v), k)
        self.assertEqual(len(sc), len(d.test_units))
        self.assertTrue(np.isfinite(sc).all())

    @unittest.skipUnless(REAL_OPT, "需要真优化器（V4_TEST_REAL_OPT=1）：no-op 优化器下参数不变，这个检查没有意义")
    def test_curve_scoring_does_not_change_training(self):
        d = make_fake_data("I1", seed=5)
        tmp = tempfile.mkdtemp(prefix="v4_lw_curve_")
        try:
            sc, files = {}, {}
            for arm in (ARM_A, ARM_B):
                for ce in (0, 4):
                    a = _ns(out=os.path.join(tmp, f"{arm}_{ce}"), curve_every=ce, steps_override=24)
                    with contextlib.redirect_stdout(io.StringIO()):
                        L.train_arms(a, d, d.train_idx, d.test_idx, d.test_units)
                    rd = L.run_dir(a.out, arm, 42)
                    sc[(arm, ce)] = np.load(os.path.join(rd, "scores.npz"))["score"]
                    files[(arm, ce)] = sorted(np.load(os.path.join(rd, "curve_scores.npz")).files)
            self.assertEqual(files[(ARM_A, 4)], ["step_24", "unit"])     # 臂 A 永远不打中间 checkpoint
            self.assertEqual(files[(ARM_B, 4)], sorted(["unit"] + [f"step_{s}" for s in (4, 8, 12, 16, 20, 24)]))
            self.assertEqual(files[(ARM_B, 0)], ["step_24", "unit"])
            for arm in (ARM_A, ARM_B):                                  # 臂 A（0）对臂 A（4）：两次独立复跑同样一致
                x, y = sc[(arm, 0)].astype(np.float64), sc[(arm, 4)].astype(np.float64)
                if d.dev.type == "cuda":
                    self.assertLess(float(np.abs(x - y).max()), 1e-5, arm)
                else:
                    self.assertTrue(np.array_equal(x, y), arm)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# =============================================================== 端到端 dry-run
class EndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="v4_lw_e2e_")
        cls.seeds = [42, 43, 44]
        d = make_fake_data("I1", n_units=160, n_camp=12, n_aw=90, n_pairs=900, seed=1)
        cls.d = d
        ds = os.path.join(cls.tmp, "ds")
        write_fake_dataset(ds, d)
        cls.ae = types.SimpleNamespace(out=os.path.join(cls.tmp, "out"), frozen=os.path.join(cls.tmp, "frozen"), B=40,
                                       seeds=cls.seeds, ctrl_seeds=[42], split=20261116,
                                       split_dir=os.path.join(ds, "train_val_test", "20261205_image_ctr_reward"),
                                       data_dir=ds)
        # 冻结替身：B1 配方用 run_pairwise 直接跑 3 个 seed（不打中间 checkpoint），当作"冻结 run"
        fa = _ns(ctrl_seeds=cls.seeds, curve_every=0)
        cfg = L.arm_cfg(fa, ARM_A)
        a = _ns(out=cls.ae.out)
        with noop_opt(), contextlib.redirect_stdout(io.StringIO()):
            for sd in cls.seeds:
                rd = os.path.join(cls.ae.frozen, "runs", f"I1_ctr20_isq_s{sd}")
                os.makedirs(rd)
                ns = R.make_namespace(fa, cfg, "I1", d, d.train_idx, d.test_idx, d.test_units)
                V4.run_pairwise(ns, d, d.train_idx, sd, rd, ())
            made = L.train_arms(a, d, d.train_idx, d.test_idx, d.test_units)
        cls.made = made
        test_idx, y_all, camp_all, is20 = R.load_test_labels(cls.ae)
        y, camp = y_all[is20], camp_all[is20]
        prep5 = R.Ev(40, seed=0).prepare(camp, y, outer=True)
        fe = {"models": {"I1": {"per_seed": {}}}}
        for sd in cls.seeds:
            dsc = R.load_score_file(os.path.join(cls.ae.frozen, "runs", f"I1_ctr20_isq_s{sd}", "scores.npz"),
                                    test_idx, is20)
            fe["models"]["I1"]["per_seed"][str(sd)] = {"camp_eq": R.camp_eq_point(prep5, y, dsc)}
        json.dump(fe, open(os.path.join(cls.ae.frozen, "eval.json"), "w"))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            L.cmd_eval(cls.ae)
        cls.eval_log = buf.getvalue()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _rd(self, arm, seed):
        return L.run_dir(self.ae.out, arm, seed)

    def test_train_ran_all_four_runs(self):
        self.assertEqual(self.made, [(ARM_A, 42), (ARM_B, 42), (ARM_B, 43), (ARM_B, 44)])
        for arm, seed in self.made:
            rd = self._rd(arm, seed)
            for fn in ("settings.json", "metrics.jsonl", "scores.npz", "curve_scores.npz", "ckpt.pt", "done.json"):
                self.assertTrue(os.path.exists(os.path.join(rd, fn)), (arm, seed, fn))
            self.assertFalse(os.path.exists(os.path.join(rd, "scores_imgview.npz")))   # 无 [MISSING]
            st = json.load(open(os.path.join(rd, "settings.json")))
            done = json.load(open(os.path.join(rd, "done.json")))
            self.assertEqual((st["lr"], st["wd"], st["dropout"], st["total_steps"], st["use_missing"]),
                             (1e-4, 0.1, 0.3, 12, False))
            self.assertEqual((st["select"], st["early_stopping"], done["steps"], done["selection"], done["early_stopping"]),
                             ("final_step（固定步数，无 val，无早停；ckpt.pt = 最后一步）", False, 12, "final_step", False))
            if arm == ARM_A:
                # 臂 A = B1 原样：pairwise 的 settings.json 本来就不记 plan_drop（循环里只有 plan_drop>0 才读它），
                # 口径以 arms.json 的臂配置为准（test_arms_json 逐字段对过 GROUPS["B1"]，其中 plan_drop=0.0）
                self.assertNotIn("plan_drop", st)
                self.assertEqual((st["label"], st["samp"]), ("ctr20", "isq"))
            else:
                self.assertEqual((st["use_missing"], st["plan_drop"]), (False, 0.0))
            z = np.load(os.path.join(rd, "scores.npz"))
            self.assertTrue(np.array_equal(z["unit"], self.d.test_units) and np.isfinite(z["score"]).all())
            rows = [json.loads(x) for x in open(os.path.join(rd, "metrics.jsonl")) if x.strip()]
            self.assertEqual(rows[-1]["step"], 12)
            steps = sorted(k for k in np.load(os.path.join(rd, "curve_scores.npz")).files if k.startswith("step_"))
            if arm == ARM_A:
                self.assertEqual((st["objective"], done["objective"], steps), ("pairwise", "pairwise", ["step_12"]))
                self.assertNotIn("l_list", rows[0])
            else:
                self.assertEqual((st["objective"], st["loss_formula"], st["bt_coef"]), ("listwise", "L_list", 0.0))
                self.assertTrue(st["label"].startswith("组内软目标（纯 Plackett-Luce"))
                self.assertEqual(done["objective"], "listwise")
                self.assertEqual(steps, ["step_12", "step_4", "step_8"])
                self.assertGreater(st["shards_per_epoch"], 0)
                for r in rows:                                          # 损失里没有 BT 项：loss ≡ l_list
                    self.assertEqual(r["loss"], r["l_list"])
                    self.assertTrue(math.isfinite(r["l_bt"]))

    def test_arms_json(self):
        aj = json.load(open(os.path.join(self.ae.out, "arms.json")))
        self.assertEqual(set(aj["single_factor_diff"]), {"obj"} | set(R.LIST_DEFAULTS))
        self.assertEqual(aj["arms"][ARM_A], dict(R.GROUPS["B1"], steps=12))
        self.assertEqual({k: aj["arms"][ARM_B][k] for k in aj["arms"][ARM_A] if k != "obj"},
                         {k: v for k, v in aj["arms"][ARM_A].items() if k != "obj"})
        self.assertEqual(aj["curve_steps"], {ARM_A: [], ARM_B: [4, 8]})
        self.assertTrue(os.path.exists(os.path.join(self.ae.out, "list_diag.json")))

    def test_arm_a_reproduces_frozen_bitwise(self):
        res = json.load(open(os.path.join(self.ae.out, "eval.json")))
        self.assertTrue(res["frozen_check"]["pass"])
        self.assertEqual(res["frozen_check"]["max_abs_diff_camp_eq"], 0.0)
        self.assertTrue(res["arm_a_reproduction"]["score_identity_pass"])
        self.assertEqual(res["arm_a_reproduction"]["score_identity_worst"], 0.0)
        self.assertEqual(list(res["arm_a_reproduction"]["camp_eq_diff_vs_frozen_same_seed"]), ["42"])
        self.assertEqual(res["arm_a_reproduction"]["camp_eq_diff_vs_frozen_same_seed"]["42"], 0.0)
        za = np.load(os.path.join(self._rd(ARM_A, 42), "scores.npz"))["score"]
        zf = np.load(os.path.join(self.ae.frozen, "runs", "I1_ctr20_isq_s42", "scores.npz"))["score"]
        self.assertTrue(np.array_equal(za, zf))

    def test_eval_json_and_report(self):
        res = json.load(open(os.path.join(self.ae.out, "eval.json")))
        self.assertIn(res["verdict"]["result"], ("PASS", "SIGNAL", "FAIL"))
        main = res["deltas"]["B_PL-B1"]
        self.assertEqual(res["verdict"]["result"],
                         L.verdict(main["camp_eq"]["delta"], main["camp_eq"]["ci95"])[0])
        self.assertEqual((main["seeds"], len(main["camp_eq"]["ci95"])), (self.seeds, 2))
        self.assertTrue(0.0 <= main["camp_eq"]["p_two_sided"] <= 1.0)
        self.assertAlmostEqual(main["camp_eq"]["delta"],
                               res["models"][ARM_B]["camp_eq_seed_mean"] - res["models"]["B1"]["camp_eq_seed_mean"],
                               places=12)
        self.assertAlmostEqual(main["camp_eq"]["delta"], np.mean(list(main["per_seed_camp_eq"].values())), places=12)
        d2 = res["deltas"]["B_PL-A_B1"]                                 # 同 job 对照：只取共同 seed
        self.assertEqual((d2["seeds"], d2["n_seeds"]), ([42], 1))
        self.assertAlmostEqual(d2["camp_eq"]["delta"],
                               res["models"][ARM_B]["per_seed"]["42"]["camp_eq"]
                               - res["models"][ARM_A]["per_seed"]["42"]["camp_eq"], places=12)
        for k in ("B1", ARM_A, ARM_B):
            self.assertIn(k, res["models"])
            self.assertTrue(math.isfinite(res["models"][k]["camp_eq_seed_mean"]))
        self.assertEqual(len(res["models"][ARM_B]["per_seed"]), 3)
        self.assertEqual(len(res["models"][ARM_A]["per_seed"]), 1)
        self.assertEqual(res["arm_configs"][ARM_A], dict(R.GROUPS["B1"], steps=12))
        self.assertEqual(res["settings"][ARM_B]["objective"], "listwise")
        self.assertIsNotNone(res["list_diag"])
        self.assertEqual(res["loss_figs"], {"loss_A_B1": "curves/loss_A_B1.svg", "loss_B_PL": "curves/loss_B_PL.svg",
                                            "l_bt_B_PL": "curves/l_bt_B_PL.svg", "l_list_B_PL": "curves/l_list_B_PL.svg"})
        self.assertEqual(res["checkpoint_figs"], {ARM_B: f"curves/ckpt_{ARM_B}.svg"})
        self.assertEqual(list(res["checkpoint_curve"][ARM_B]), ["4", "8", "12"])
        md = open(os.path.join(self.ae.out, "report.md")).read()
        v = res["verdict"]["result"]
        for needle in ("## 结论", "## 产物路径", "## 未决问题", f"**{v}**", "| B_PL（纯 listwise PL） |",
                       "| B_PL-B1 |", "| B_PL-A_B1 |", "## 1. 设计与单因素核对", "## 4. 训练 loss 曲线",
                       "## 5. checkpoint 诊断曲线", "## 6. 读数注意事项"):
            self.assertIn(needle, md)
        # 第 4 节的 loss 表必须有列、有数（列解析曾写错成 "@" in t，整张表会空掉而测试仍是绿的）
        self.assertIn("| 量 | @12 |", md)
        for lab in ("A_B1 pairwise BCE", "B_PL loss", "B_PL L_list", "B_PL L_bt（诊断，不进损失）"):
            line = next(x for x in md.splitlines() if x.startswith(f"| {lab} |"))
            self.assertRegex(line, r"\| \d+\.\d+ \|$", line)
        self.assertIn("L_list 从开头 12 步均值", md.split("## 未决问题")[1].split("---")[0])   # 未决问题 3 带实测
        # 报告里不该出现 nan
        self.assertNotIn("nan", md)
        self.assertIn("[verdict]", self.eval_log)
        for f in os.listdir(os.path.join(self.ae.out, "curves")):
            ET.fromstring(open(os.path.join(self.ae.out, "curves", f)).read())


if __name__ == "__main__":
    prog = unittest.main(verbosity=2, exit=False)
    ok = prog.result.wasSuccessful()
    print("LISTWISE_TESTS_OK" if ok else "LISTWISE_TESTS_FAILED",
          f"ran={prog.result.testsRun} failures={len(prog.result.failures)} errors={len(prog.result.errors)} "
          f"real_opt={REAL_OPT} device={DEV}", flush=True)
    sys.exit(0 if ok else 1)
