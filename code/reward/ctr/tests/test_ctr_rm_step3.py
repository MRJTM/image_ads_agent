#!/usr/bin/env python3
"""item 49 Step 3 的单元测试（纯逻辑，不训练）。

覆盖：
  - C1/C2/C3 三种融合结构：前向有限、缺 img/plan/struct 时不 NaN、[MISSING] 会改变输出且能拿到梯度；
  - 无 BatchNorm；参数量在实现后记录的区间内（并打印实际值）；
  - ckpt 里带 model_config，且能据它重建同结构并 load_state_dict；
  - pairwise 训练循环（含 plan_drop、[MISSING]）在合成数据上 dry-run，三种结构都能落盘；
  - Step 3 runner 的组表/超参：6 组 × {4000, 8000}，lr 1e-4 / wd 0.1 / dropout 0.3。

  python3 code/reward/ctr/tests/test_ctr_rm_step3.py
"""
import contextlib
import json
import math
import os
import sys
import tempfile
import types
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
CTR_DIR = os.path.join(_REPO_ROOT, "code", "reward", "ctr")
from code.reward.ctr.model import ctr_rm_v4 as V4  # noqa: E402
from code.reward.ctr.train import train_ctr_rm_v4_step3 as S3  # noqa: E402
from code.reward.ctr.tests.test_ctr_rm_v4 import noop_opt, make_fake_data  # noqa: E402

assert os.path.abspath(V4.__file__).startswith(CTR_DIR + os.sep), V4.__file__

DEV = os.environ.get("V4_TEST_DEVICE", "cpu")
REAL_OPT = os.environ.get("V4_TEST_REAL_OPT", "0") == "1"
DIM = 768
STRUCT = 88
# 实现后实测（struct 88 / vision 768 / text 768 / plan 512 / out 256）
PARAM_RANGES = {"C1": (1.4e6, 1.7e6), "C2": (1.4e6, 1.7e6), "C3": (2.1e6, 2.5e6)}


def fake_d():
    return types.SimpleNamespace(dim=DIM)


def inputs(b=5, seed=0, dev=DEV):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, V4.MAX_IMAGES, DIM, generator=g).to(dev)
    mask = torch.rand(b, V4.MAX_IMAGES, generator=g).to(dev) > 0.2
    mask[:, 0] = True
    t = torch.randn(b, DIM, generator=g).to(dev)
    q = torch.randn(b, DIM, generator=g).to(dev)
    st = torch.randn(b, STRUCT, generator=g).to(dev).abs()
    ocr = torch.randn(b, V4.MAX_IMAGES, 512, generator=g).to(dev)
    om = torch.rand(b, V4.MAX_IMAGES, generator=g).to(dev) > 0.3
    return x, mask, t, q, st, ocr, om


class FusionTest(unittest.TestCase):
    def _nets(self):
        for m in V4.C_MODELS:
            torch.manual_seed(0)
            net = V4.build_step3_net(m, fake_d(), 0.3).to(DEV).eval()
            yield m, net

    def test_params_and_no_batchnorm(self):
        counts = {}
        for m, net in self._nets():
            n = V4.count_params(net)
            counts[m] = n
            lo, hi = PARAM_RANGES[m]
            self.assertTrue(lo <= n <= hi, (m, n, lo, hi))
            self.assertFalse(any(isinstance(x, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)) for x in net.modules()))
            for name in ("enc.miss_img", "enc.miss_plan", "enc.miss_struct"):
                self.assertIn(name, dict(net.named_parameters()), (m, name))
        print("PARAMS", counts)

    def test_forward_missing_and_grad(self):
        args = inputs(seed=3)
        x, mask, t, q, st, ocr, om = args
        for m, net in self._nets():
            with torch.no_grad():
                s = net.score(x, mask, t, q, st, ocr=ocr, ocr_mask=om)
            self.assertEqual(tuple(s.shape), (5,), m)
            self.assertTrue(torch.isfinite(s).all(), m)
            mask2 = mask.clone()
            mask2[1] = False                      # img 缺失
            om2 = om.clone()
            om2[2] = False                        # plan 缺失
            st2 = st.clone()
            st2[3] = 0                            # struct 缺失
            with torch.no_grad():
                s2 = net.score(x, mask2, t, q, st2, ocr=ocr, ocr_mask=om2)
                s3 = net.score(x, mask, t, q, st, ocr=None)          # 完全没有 plan
            self.assertTrue(torch.isfinite(s2).all() and torch.isfinite(s3).all(), m)
            self.assertFalse(torch.equal(s, s2), m)                  # [MISSING] 确实改变了输出
            net.train()
            net.zero_grad()
            net.score(x, mask2, t, q, st2, ocr=ocr, ocr_mask=om2).sum().backward()
            self.assertGreater(float(net.enc.miss_img.grad.abs().sum()), 0.0, m)
            self.assertGreater(float(net.enc.miss_plan.grad.abs().sum()), 0.0, m)
            self.assertGreater(float(net.enc.miss_struct.grad.abs().sum()), 0.0, m)

    def test_config_roundtrip(self):
        for m, net in self._nets():
            cfg = net.model_config()
            self.assertEqual(cfg["model_class"], {"C1": "FusionC1", "C2": "FusionC2", "C3": "FusionC3"}[m])
            cls = getattr(V4, cfg["model_class"])
            kw = {k: v for k, v in cfg.items() if k != "model_class"}
            net2 = cls(**kw).to(DEV)
            net2.load_state_dict(net.state_dict(), strict=True)
            net2.eval()
            x, mask, t, q, st, ocr, om = inputs(seed=4)
            with torch.no_grad():
                self.assertTrue(torch.equal(net.score(x, mask, t, q, st, ocr=ocr, ocr_mask=om),
                                            net2.score(x, mask, t, q, st, ocr=ocr, ocr_mask=om)), m)

    def test_c3_head_in_features(self):
        torch.manual_seed(0)
        net = V4.build_step3_net("C3", fake_d(), 0.3).to(DEV)
        out = net._cfg["out"]
        self.assertEqual(out, 256)
        self.assertEqual(net.head[0].in_features, 6 * out + 3)
        self.assertEqual(net.head[0].in_features, 1539)

    def test_c3_self_attn_and_type_emb_grad(self):
        torch.manual_seed(0)
        net = V4.build_step3_net("C3", fake_d(), 0.3).to(DEV).train()
        x, mask, t, q, st, ocr, om = inputs(b=4, seed=7)
        net.zero_grad()
        loss = net.score(x, mask, t, q, st, ocr=ocr, ocr_mask=om).sum()
        loss.backward()
        sa_params = list(net.self_attn.named_parameters())
        self.assertGreater(len(sa_params), 0)
        for name, p in sa_params:
            self.assertIsNotNone(p.grad, f"self_attn.{name} 缺少梯度")
        sa_grad_norm = float(torch.sqrt(sum(p.grad.detach().pow(2).sum() for _, p in sa_params)))
        self.assertGreater(sa_grad_norm, 0.0)
        self.assertIsNotNone(net.type_emb.grad)
        type_emb_grad_norm = float(net.type_emb.grad.detach().norm())
        self.assertGreater(type_emb_grad_norm, 0.0)

    def test_c3_self_attn_perturbation_changes_score(self):
        torch.manual_seed(0)
        net = V4.build_step3_net("C3", fake_d(), 0.3).to(DEV).eval()
        x, mask, t, q, st, ocr, om = inputs(b=4, seed=8)
        with torch.no_grad():
            s0 = net.score(x, mask, t, q, st, ocr=ocr, ocr_mask=om).clone()
            for p in net.self_attn.parameters():
                p.add_(0.1)
            s1 = net.score(x, mask, t, q, st, ocr=ocr, ocr_mask=om)
        max_diff = float((s1 - s0).abs().max())
        self.assertGreater(max_diff, 0.0)
        self.assertFalse(torch.allclose(s0, s1))

    def test_c3_all_missing_modalities(self):
        torch.manual_seed(0)
        net = V4.build_step3_net("C3", fake_d(), 0.3).to(DEV).eval()
        b = 4
        x, mask, t, q, st, ocr, om = inputs(b=b, seed=9)
        zero_img = torch.zeros_like(mask)
        zero_plan = torch.zeros_like(om)
        cases = [
            ("img_all_missing", zero_img, ocr, om),
            ("plan_all_missing_mask", mask, ocr, zero_plan),
            ("plan_all_missing_none", mask, None, None),
            ("both_all_missing_mask", zero_img, ocr, zero_plan),
            ("both_all_missing_none", zero_img, None, None),
        ]
        with torch.no_grad():
            for name, m_in, ocr_in, om_in in cases:
                s = net.score(x, m_in, t, q, st, ocr=ocr_in, ocr_mask=om_in)
                self.assertEqual(tuple(s.shape), (b,), name)
                self.assertTrue(torch.isfinite(s).all(), name)


class TrainDryRunTest(unittest.TestCase):
    def test_pairwise_with_plan_drop(self):
        d = make_fake_data("I1", n_units=96, n_camp=10, n_aw=40, n_pairs=600, seed=2, dev=DEV)
        tmp = tempfile.mkdtemp(prefix="v4_step3_")
        vals = {}
        with noop_opt():
            for m in V4.C_MODELS:
                rd = os.path.join(tmp, "runs", f"{m}_s42")
                os.makedirs(rd)
                cfg = dict(model=m, steps=6, lr=1e-4, wd=0.1, dropout=0.3, use_missing=False, plan_drop=0.5)
                a = types.SimpleNamespace(batch=16, plan_emb=None)
                ns = S3.S.make_namespace(a, cfg, m, d, d.train_idx, d.test_idx, d.test_units)
                done = V4.run_pairwise(ns, d, d.train_idx, 42, rd, set())
                self.assertEqual(done["steps"], 6)
                z = np.load(os.path.join(rd, "scores.npz"))
                self.assertGreater(len(z["score"]), 0)
                self.assertTrue(np.isfinite(z["score"]).all())
                st = json.load(open(os.path.join(rd, "settings.json")))
                self.assertGreater(st["n_params"], 1_000_000)
                self.assertEqual(st["config"]["model_class"], {"C1": "FusionC1", "C2": "FusionC2",
                                                               "C3": "FusionC3"}[m])
                ck = torch.load(os.path.join(rd, "ckpt.pt"), map_location="cpu")
                self.assertEqual(ck["model_kind"], m)
                vals[m] = (st["n_params"], len(z["score"]))
        print("DRYRUN", vals)


class EvalDryRunTest(unittest.TestCase):
    def test_cmd_eval_end_to_end(self):
        import shutil
        from code.reward.ctr.tests.test_ctr_rm_v4 import write_fake_dataset

        tmp = tempfile.mkdtemp(prefix="v4_step3_eval_")
        try:
            ds = os.path.join(tmp, "ds")
            data = {m: make_fake_data(m, seed=1, dev=DEV) for m in ("I0", "I1")}
            write_fake_dataset(ds, data["I1"])
            out = os.path.join(tmp, "out")
            frozen = os.path.join(tmp, "frozen")
            seeds = [42, 43]
            a = types.SimpleNamespace(batch=16, plan_emb=None)
            with noop_opt():
                for mdl in ("I0", "I1"):
                    d = data[mdl]
                    for sd in seeds:
                        rd = os.path.join(frozen, "runs", f"{mdl}_ctr20_isq_s{sd}")
                        os.makedirs(rd)
                        cfg = dict(model=mdl, steps=4, lr=1e-4, wd=0.1, dropout=0.3, use_missing=False, plan_drop=0.0)
                        ns = S3.S.make_namespace(a, cfg, mdl, d, d.train_idx, d.test_idx, d.test_units)
                        V4.run_pairwise(ns, d, d.train_idx, sd, rd, set())
                d1 = data["I1"]
                for gname, pdrop in (("C1_4k_nodrop", 0.0), ("C1_4k", 0.3)):
                    for sd in seeds:
                        rd = S3.run_dir(out, gname, sd)
                        os.makedirs(rd)
                        cfg = dict(model="C1", steps=4, lr=1e-4, wd=0.1, dropout=0.3, use_missing=False,
                                   plan_drop=pdrop)
                        ns = S3.S.make_namespace(a, cfg, "C1", d1, d1.train_idx, d1.test_idx, d1.test_units)
                        V4.run_pairwise(ns, d1, d1.train_idx, sd, rd, set())
            ae = types.SimpleNamespace(
                out=out, frozen=frozen, B=40, groups=["C1_4k"], seeds=seeds, split=20261116,
                split_dir=os.path.join(ds, "train_val_test", "20261205_image_ctr_reward"), data_dir=ds)
            test_idx, y_all, camp_all, is20 = S3.S.load_test_labels(ae)
            y, camp = y_all[is20], camp_all[is20]
            prep5 = S3.S.Ev(40, seed=0).prepare(camp, y)
            fe = {"models": {m: {"per_seed": {}} for m in ("I0", "I1")}}
            for m in ("I0", "I1"):
                for sd in seeds:
                    dsc = S3.S.load_score_file(os.path.join(frozen, "runs", f"{m}_ctr20_isq_s{sd}", "scores.npz"),
                                               test_idx, is20)
                    fe["models"][m]["per_seed"][str(sd)] = {"camp_eq": S3.S.camp_eq_point(prep5, y, dsc)}
            json.dump(fe, open(os.path.join(frozen, "eval.json"), "w"))
            with contextlib.redirect_stdout(open(os.devnull, "w")):
                S3.cmd_eval(ae)
            res = json.load(open(os.path.join(out, "eval.json")))
            self.assertTrue(res["frozen_check"]["pass"])
            self.assertEqual(res["frozen_check"]["max_abs_diff_camp_eq"], 0.0)
            for k in ("B0", "B1", "C1_4k_nodrop", "C1_4k"):
                self.assertIn(k, res["models"])
                self.assertAlmostEqual(res["models"][k]["camp_eq_seed_mean"],
                                       np.mean(res["models"][k]["camp_eq_seed_vals"]), places=9)
            # 只有严格对照组才出现在 vs 冻结表；drop=0.1 组不进 vs B1
            self.assertIn("C1_4k_nodrop-B1", res["deltas_vs_frozen"])
            self.assertNotIn("C1_4k-B1", res["deltas_vs_frozen"])
            self.assertIn("C1_4k-C1_4k_nodrop", res["deltas_within"])
            md = open(os.path.join(out, "report_step3.md")).read()
            for needle in ("## 1. 主表", "## 3. 严格口径", "## 4. plan_drop=0.1",
                           "### 4a. plan_drop", "## 6. 训练 loss", "## 7. checkpoint", "## 8. 等价性"):
                self.assertIn(needle, md)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class RunnerConfigTest(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(list(S3.GROUPS3), [
            "C1_4k_nodrop", "C2_4k_nodrop", "C3_4k_nodrop",
            "C1_4k", "C1_8k", "C2_4k", "C2_8k", "C3_4k", "C3_8k"])
        self.assertEqual({g["steps"] for g in S3.GROUPS3.values()}, {4000, 8000})
        self.assertEqual({g["model"] for g in S3.GROUPS3.values()}, {"C1", "C2", "C3"})
        self.assertEqual(S3.STRICT_GROUPS, ["C1_4k_nodrop", "C2_4k_nodrop", "C3_4k_nodrop"])
        self.assertTrue(all(S3.GROUPS3[g]["plan_drop"] == 0.0 for g in S3.STRICT_GROUPS))
        self.assertTrue(all(S3.GROUPS3[g]["plan_drop"] == 0.1 for g in S3.DROP_GROUPS))
        self.assertEqual(S3.ND_OF, {"C1_4k": "C1_4k_nodrop", "C2_4k": "C2_4k_nodrop", "C3_4k": "C3_4k_nodrop"})
        self.assertEqual(set(S3.BASE_HYP), {"lr", "wd", "dropout", "batch", "plan_drop"})
        self.assertEqual(S3.BASE_HYP["lr"], 1e-4)
        self.assertEqual(S3.BASE_HYP["wd"], 0.1)
        self.assertEqual(S3.BASE_HYP["dropout"], 0.3)


if __name__ == "__main__":
    prog = unittest.main(verbosity=2, exit=False)
    ok = prog.result.wasSuccessful()
    print("STEP3_TESTS_OK" if ok else "STEP3_TESTS_FAILED",
          f"ran={prog.result.testsRun} failures={len(prog.result.failures)} errors={len(prog.result.errors)} "
          f"real_opt={REAL_OPT} device={DEV}", flush=True)
    sys.exit(0 if ok else 1)