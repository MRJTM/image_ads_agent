#!/usr/bin/env python3
"""eval_harness_v2 的单元测试（纯逻辑 + 合成数据；不读真实数据、不加载 ckpt、不训练）。

覆盖：
  pair    PairAcc（带 / 不带价值权重）== ctr_rm_v2_eval.wauc == 暴力展开的加权 AUC（ties 记 0.5）；分块累加与一次性算一致
  plan    第 0 行权重全 1 ⇒ 点估计就是无加权指标；camp2 / camp1 / grp2 / grp3 的权重结构与暴力重算一致；
          同 group 的 campaign 共享外层计数；簇内重采样保持每个簇的 pair 总数
  legacy  legacy_prepare / legacy_metrics / legacy_delta 与真实旧代码（ctr_rm_v2_eval.Evaluator、run_v4_83d.Ev/metrics/delta）
          同随机数序列、逐位相同；用旧 prep 拼出的 Plan 走新引擎（float64）与旧 agg（float32）一致
          —— 即 v2 的 camp2 方案 = 旧评估器的重采样结构，只是换了估计量
  stats   统一估计量：点估计 == 逐 seed 指标均值 == 重采样第 0 行；Δ 的点 == 两侧点之差；Holm；MDE80 = 2.8016·SE
  windows L / X / XL / XS / Xin 的窗口定义（campaign 级 OOT 的有效性）

  .venv/bin/python code/reward/ctr/tests/test_eval_harness_v2.py
"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.eval import eval_harness_v2 as H  # noqa: E402
from code.reward.ctr.eval.ctr_rm_v2_eval import Evaluator, holm, wauc  # noqa: E402


def brute_auc(y, d, w):
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    num = 0.0
    for i in pos:
        num += w[i] * ((w[neg] * (d[i] > d[neg])).sum() + 0.5 * (w[neg] * (d[i] == d[neg])).sum())
    return num / (w[pos].sum() * w[neg].sum())


def make_table(rng, n=900, n_units=1200, n_camp=60):
    camps = np.array([f"c{i:03d}" for i in range(n_camp)])
    grp_of = {c: f"g{int(c[1:]) // 3:03d}" for c in camps}
    camp = camps[rng.integers(0, n_camp, n)]
    return dict(camp=camp, grp=np.array([grp_of[c] for c in camp]),
                ua=rng.integers(0, n_units, n), ub=rng.integers(0, n_units, n),
                da=rng.integers(20261101, 20261129, n), db=rng.integers(20261101, 20261129, n),
                sa=rng.integers(1000, 9000, n), sb=rng.integers(1000, 9000, n),
                is20=rng.random(n) < 0.8, y=rng.random(n) < 0.5)


def fake_scores(rng, T, groups=("I1", "I0"), seeds=(42, 43, 44)):
    n_units = int(max(T["ua"].max(), T["ub"].max())) + 1
    pos = np.arange(n_units)
    SC = {g: {s: rng.normal(size=n_units).astype(np.float32) for s in seeds} for g in groups}
    return SC, pos


def run_window(T, SC, pos, idx, schemes, groups, B, seed=0, want_show=False):
    H.log = lambda m: None                                                  # 测试里不打印进度
    H._CTX.update(T=T, scores=SC, pos=pos)
    return H.eval_window(("syn", np.asarray(idx), schemes, groups, B, seed, want_show, 10 ** 9))


class TestPairAcc(unittest.TestCase):
    def test_matches_wauc_and_bruteforce(self):
        rng = np.random.default_rng(1)
        n, R = 400, 9
        y = rng.random(n) < 0.4
        d = rng.integers(-6, 7, n).astype(np.float64)            # 大量 ties
        W = np.vstack([np.ones((1, n)), rng.integers(0, 5, (R - 1, n))]).astype(np.float64)
        v = rng.random(n) + 0.01
        acc = H.PairAcc(y, d, R, {"pair_auc": np.ones(n), "v": v})
        acc.add(0, W[:3])
        acc.add(3, W[3:6])
        acc.add(6, W[6:])
        legacy = wauc(y, d, W.astype(np.float32))
        self.assertLess(np.abs(acc.out["pair_auc"] - legacy).max(), 1e-6)
        for r in range(R):
            self.assertAlmostEqual(acc.out["pair_auc"][r], brute_auc(y, d, W[r]), places=12)
            self.assertAlmostEqual(acc.out["v"][r], brute_auc(y, d, W[r] * v), places=12)
            self.assertAlmostEqual(acc.acc[r], float((W[r] * ((d > 0) == y)).sum() / W[r].sum()), places=12)
        self.assertEqual(acc.out["pair_auc"][0], wauc(y, d, np.ones((1, n)))[0])

    def test_nan_when_one_class_vanishes(self):
        y = np.array([True, True, False, False])
        d = np.array([1.0, 2.0, 0.5, 3.0])
        acc = H.PairAcc(y, d, 3, {"pair_auc": np.ones(4)})
        W = np.array([[1, 1, 1, 1], [0, 0, 1, 1], [1, 1, 0, 0]], np.float64)
        acc.add(0, W)
        self.assertFalse(np.isnan(acc.out["pair_auc"][0]))
        self.assertTrue(np.isnan(acc.out["pair_auc"][1]) and np.isnan(acc.out["pair_auc"][2]))


class TestPlan(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)
        self.T = make_table(self.rng)
        self.n = len(self.T["y"])
        self.B = 40

    def test_row0_is_unweighted_point_and_chunking_is_exact(self):
        SC, pos = fake_scores(self.rng, self.T)
        win = H.Win("syn", self.T, np.arange(self.n))
        for schemes in (("camp2", "grp2", "camp1", "grp1", "grp3"),):
            _, out = run_window(self.T, SC, pos, np.arange(self.n), schemes, ["I1", "I0"], self.B, want_show=True)
        s42 = (SC["I1"][42][pos[win.ua]] - SC["I1"][42][pos[win.ub]]).astype(np.float64)
        for scheme in schemes:
            r = out[scheme][("I1", 42)]
            self.assertEqual(r["pair_auc"][0], wauc(win.y, s42, np.ones((1, self.n)))[0])
            self.assertEqual(r["pair_acc"][0], float(((s42 > 0) == win.y).mean()))
            for key in r:
                self.assertEqual(len(r[key]), self.B + 1)
            # camp-eq 点估计 = 每个合格 campaign 的无加权 AUC 的算术平均（旧口径 camp_eq_point）
            aucs = [wauc(win.y[ix], s42[ix], np.ones((1, len(ix))))[0] for ix, c in zip(win.camp_ix, range(len(win.camp_ix)))
                    if len(ix) >= 5 and 0 < win.y[ix].sum() < len(ix)]
            self.assertAlmostEqual(r["camp_eq"][0], float(np.mean(aucs)), places=12)
            aucs1 = [wauc(win.y[ix], s42[ix], np.ones((1, len(ix))))[0] for ix in win.camp_ix if 0 < win.y[ix].sum() < len(ix)]
            self.assertAlmostEqual(r["camp_all"][0], float(np.mean(aucs1)), places=12)
            # camp_pw 点估计 = campaign 内 pos×neg 组合上的 pooled AUC（pair 加权的 within-campaign AUC）
            num = den = 0.0
            for ix in win.camp_ix:
                if 0 < win.y[ix].sum() < len(ix):
                    num += brute_auc(win.y[ix], s42[ix], np.ones(len(ix))) * win.y[ix].sum() * (~win.y[ix]).sum()
                    den += win.y[ix].sum() * (~win.y[ix]).sum()
            self.assertAlmostEqual(r["camp_pw"][0], num / den, places=12)
            # 一次性算 vs 分块： camp2 的 pair AUC 与 brute force 逐行一致
            if scheme == "camp2":
                plan = H.make_plan(scheme, win, self.B, 0)
                Om = plan.outer[0][1]
                for b in (1, 7, self.B):
                    Wb = plan.weights(np.array([b]))[0]
                    self.assertAlmostEqual(r["pair_auc"][b], brute_auc(win.y, s42, Wb), places=10)
                    for c in range(len(win.camp)):          # campaign 内重采样不改变 pair 数；外层计数整簇同乘
                        self.assertEqual(Wb[win.camp_ix[c]].sum(), len(win.camp_ix[c]) * Om[b, c])
            if scheme == "grp2":
                plan = H.make_plan(scheme, win, self.B, 0)
                Wb = plan.weights(np.array([5]))[0]
                for g in np.unique(win.gc):
                    self.assertEqual(Wb[win.gc == g].sum(), (win.gc == g).sum() * plan.outer[0][1][5, g])

    def test_single_layer_closed_form(self):
        SC, pos = fake_scores(self.rng, self.T, groups=("I1",), seeds=(42,))
        win = H.Win("syn", self.T, np.arange(self.n))
        _, out = run_window(self.T, SC, pos, np.arange(self.n), ("camp1", "grp1"), ["I1"], self.B)
        s42 = (SC["I1"][42][pos[win.ua]] - SC["I1"][42][pos[win.ub]]).astype(np.float64)
        for scheme, code in (("camp1", win.cc), ("grp1", win.gc)):
            plan = H.make_plan(scheme, win, self.B, 0)
            O = plan.outer[0][1]
            fixed = np.array([wauc(win.y[win.camp_ix[c]], s42[win.camp_ix[c]], np.ones((1, len(win.camp_ix[c]))))[0]
                              for c in win.sel_eq])
            r = out[scheme][("I1", 42)]
            for b in (0, 3, self.B):
                ow = O[b, code[win.camp_pos[win.sel_eq]]]      # 每个 campaign 的外层权重（grp1 下 = 所在 group 的计数）
                self.assertAlmostEqual(r["camp_eq"][b], float((ow * fixed).sum() / ow.sum()), places=12)
                self.assertAlmostEqual(r["pair_auc"][b], brute_auc(win.y, s42, O[b, code].astype(np.float64)), places=10)

    def test_camp_aggs_with_small_campaigns(self):
        """真实数据里有很多「两类都有但不足 5 pair」的 campaign：camp-eq 的资格掩码必须同时作用于 AUC 和权重。
        每种方案逐行对暴力重算：campaign 内 AUC 只用簇内权重，外层权重在聚合时乘；外层计数为 0 或 AUC 为 NaN 的 campaign 不进均值。"""
        rng = np.random.default_rng(11)
        T = make_table(rng, n=700, n_camp=140)                  # 平均 5 pair/campaign → 大量小 campaign
        SC, pos = fake_scores(rng, T, groups=("I1",), seeds=(42,))
        n = len(T["y"])
        win = H.Win("syn", T, np.arange(n))
        self.assertLess(len(win.sel_eq), len(win.sel))
        schemes = ("camp2", "grp2", "grp3", "camp1", "grp1")
        _, out = run_window(T, SC, pos, np.arange(n), schemes, ["I1"], 40)
        d = (SC["I1"][42][pos[win.ua]] - SC["I1"][42][pos[win.ub]]).astype(np.float64)
        spec = (("camp_all", win.both, np.ones(len(win.camp))), ("camp_eq", win.both & (win.n_c >= 5), np.ones(len(win.camp))),
                ("camp_pw", win.both, (win.n1_c * (win.n_c - win.n1_c)).astype(np.float64)))
        for scheme in schemes:
            plan = H.make_plan(scheme, win, 40, 0)
            r = out[scheme][("I1", 42)]
            for b in (0, 5, 40):
                inner = plan.M[b].astype(np.float64) if plan.M is not None else np.ones(n)
                ow = plan.camp_weight(win.camp_pos)[b]             # 每个 campaign 的外层权重 (C,)
                a = np.full(len(win.camp), np.nan)
                for c, ix in enumerate(win.camp_ix):
                    if (inner[ix] * win.y[ix]).sum() > 0 and (inner[ix] * (~win.y[ix])).sum() > 0:
                        a[c] = brute_auc(win.y[ix], d[ix], inner[ix])
                for name, elig, extra in spec:
                    m = elig & np.isfinite(a) & (ow > 0)
                    self.assertAlmostEqual(r[name][b], float((ow[m] * extra[m] * a[m]).sum() / (ow[m] * extra[m]).sum()),
                                           places=10, msg=f"{scheme}/{name}/b={b}")

    def test_three_level_structure(self):
        win = H.Win("syn", self.T, np.arange(self.n))
        plan = H.make_plan("grp3", win, self.B, 0)
        self.assertIsNotNone(plan.M)
        (mid, Om), (gcode, Og) = plan.outer
        for b in (0, 2, self.B):
            Wb = plan.weights(np.array([b]))[0]
            self.assertTrue(np.allclose(Wb, plan.M[b].astype(np.float64) * Om[b, mid] * Og[b, gcode]))
            # 每组总权重 = Σ_campaign O_mid × 该 campaign 的 pair 数（campaign 内重采样不改变 pair 数）
            for g in np.unique(gcode):
                tot = Og[b, g] * sum((win.cc == c).sum() * Om[b, c] for c in np.unique(mid[gcode == g]))
                self.assertEqual(Wb[gcode == g].sum(), tot)
        self.assertTrue(np.all(plan.weights(np.array([0])) == 1))


class TestLegacy(unittest.TestCase):
    def _prep(self, n=500, B=30):
        rng = np.random.default_rng(3)
        T = make_table(rng, n=n, n_camp=40)
        d = (rng.normal(size=n)).astype(np.float64)
        return rng, T, d

    def test_prepare_matches_real_evaluator(self):
        _, T, d = self._prep()
        for mp_ in (5, 1):
            mine = H.legacy_prepare(np.random.default_rng(0), T["camp"], T["y"], 30, mp_)
            from code.reward.ctr.train import train_ctr_rm_v4 as S  # Step 1+2 的 runner（import torch）
            reals = [S.Ev(30, seed=0).prepare(T["camp"], T["y"], outer=True, min_pairs=mp_)]
            if mp_ == 5:
                reals.append(Evaluator(30, seed=0).prepare(T["camp"], T["y"]))   # 冻结基线用的评估器
            for real in reals:
                self.assertEqual(mine["camps"], real["camps"])
                self.assertTrue(np.array_equal(mine["outer"], real["outer"]))
                for (ia, Wa), (ib, Wb) in zip(mine["inner"], real["inner"]):
                    self.assertTrue(np.array_equal(ia, ib))
                    self.assertTrue(np.array_equal(Wa, Wb))

    def test_metrics_and_delta_match_real_code(self):
        from code.reward.ctr.train import train_ctr_rm_v4 as S
        rng, T, d = self._prep()
        p5 = H.legacy_prepare(np.random.default_rng(0), T["camp"], T["y"], 30, 5)
        p1 = H.legacy_prepare(np.random.default_rng(0), T["camp"], T["y"], 30, 1)
        d2 = (rng.normal(size=len(d))).astype(np.float64)
        a, b = H.legacy_metrics(p5, p1, T["y"], d), S.metrics(p5, p1, T["y"], d)
        a2, b2 = H.legacy_metrics(p5, p1, T["y"], d2), S.metrics(p5, p1, T["y"], d2)
        for k in ("camp_eq", "camp_all", "pair_auc", "pair_acc"):
            self.assertEqual(a[k], b[k])
        self.assertEqual(a["camp_eq_ci"], b["camp_eq_ci"])
        self.assertTrue(np.array_equal(a["_g5"], b["_g5"]) and np.array_equal(a["_g1"], b["_g1"]))
        x = H.legacy_delta(a["_g5"], a2["_g5"], a["camp_eq"], a2["camp_eq"])
        y = S.delta(b["_g5"], b2["_g5"], b["camp_eq"], b2["camp_eq"])
        self.assertEqual(x, y)

    def test_camp2_plan_from_legacy_prep_equals_legacy_agg(self):
        """把旧 prep 的权重装进新引擎：camp-eq / camp_all 的每一行都与旧 agg 一致（float32 vs float64）。"""
        rng, T, _ = self._prep(n=600)
        B, n = 30, len(T["y"])
        win = H.Win("syn", T, np.arange(n))
        d = rng.normal(size=n).astype(np.float64)
        for mp_, key in ((5, "camp_eq"), (1, "camp_all")):
            prep = H.legacy_prepare(np.random.default_rng(0), T["camp"], T["y"], B, mp_)
            plan = H.Plan.__new__(H.Plan)
            plan.B, plan.n, plan.M, plan.outer = B, n, np.zeros((B + 1, n), np.int16), [(win.cc, prep["outer"].astype(np.int16))]
            for ix, W in prep["inner"]:
                plan.M[:, ix] = W.astype(np.int16)
            A, sel = H.camp_auc(win, plan, d)
            got = H.camp_aggs(win, plan, A, sel)[key]
            ref = H.legacy_agg(prep, T["y"], d)
            self.assertTrue(np.allclose(got, ref, atol=2e-6, equal_nan=True), f"{key}: max diff {np.nanmax(np.abs(got - ref))}")
            self.assertAlmostEqual(got[0], ref[0], places=6)


class TestStats(unittest.TestCase):
    def test_seed_mean_estimator(self):
        rng = np.random.default_rng(11)
        T = make_table(rng)
        SC, pos = fake_scores(rng, T)
        _, out = run_window(T, SC, pos, np.arange(len(T["y"])), ("camp2",), ["I1", "I0"], 50, want_show=True)
        levels, deltas, hadj = H.assemble({"syn": out}, [("I1", "I0")])
        lv = levels["syn"]["camp2"]["I1"]
        for m in ("pair_auc", "camp_eq", "camp_all", "camp_pw", "pair_acc", "pair_auc_show"):
            pts = [out["camp2"][("I1", s)][m][0] for s in (42, 43, 44)]
            self.assertAlmostEqual(lv[m]["point"], float(np.mean(pts)), places=12)
            reps = np.mean([out["camp2"][("I1", s)][m] for s in (42, 43, 44)], 0)
            self.assertEqual(lv[m]["ci95"], [float(x) for x in np.nanpercentile(reps[1:], [2.5, 97.5])])
            self.assertEqual(lv[m]["seed_vals"], pts)
        dd = deltas["syn"]["camp2"]["pair_auc"]["I1-I0"]
        rx = np.stack([out["camp2"][("I1", s)]["pair_auc"] for s in (42, 43, 44)])
        ry = np.stack([out["camp2"][("I0", s)]["pair_auc"] for s in (42, 43, 44)])
        self.assertAlmostEqual(dd["delta"], float((rx[:, 0] - ry[:, 0]).mean()), places=12)
        drep = (rx - ry).mean(0)
        self.assertEqual(dd["ci95"], [float(x) for x in np.nanpercentile(drep[1:], [2.5, 97.5])])
        self.assertAlmostEqual(dd["mde80"], H.Z_MDE * np.nanstd(drep[1:], ddof=1), places=12)
        self.assertEqual(dd["n_pos"] + dd["n_neg"], 3)
        # 配对：两个模型的分数完全相同 ⇒ 每一行 Δ 都恰好是 0（评估集重采样的噪声被消掉）
        _, out2 = run_window(T, {"I1": SC["I1"], "I0": SC["I1"]}, pos, np.arange(len(T["y"])), ("camp2",), ["I1", "I0"], 50)
        _, dd2, _ = H.assemble({"syn": out2}, [("I1", "I0")])
        for m in ("pair_auc", "camp_eq"):
            self.assertTrue(np.allclose(dd2["syn"]["camp2"][m]["I1-I0"]["ci95"], 0.0))
            self.assertEqual(dd2["syn"]["camp2"][m]["I1-I0"]["se"], 0.0)
        # 独立随机分数（合成数据）⇒ Var(Δ) ≈ Var(level_x) + Var(level_y)；真实模型分数正相关时 Var(Δ) 会更小
        var_sum = levels["syn"]["camp2"]["I1"]["pair_auc"]["se_boot"] ** 2 + levels["syn"]["camp2"]["I0"]["pair_auc"]["se_boot"] ** 2
        self.assertLess(abs(dd["se"] ** 2 / var_sum - 1.0), 0.25)
        self.assertEqual(hadj["syn"]["camp2"]["pair_auc"], {"primary": {"I1-I0": dd["p_boot"]}})

    def test_holm_and_delta_edge_cases(self):
        R = np.full((3, 6), 0.6)
        R[:, 0] = [0.6, 0.61, 0.59]
        R2 = R - 0.02
        dd = H.delta_stats(R, R2)
        self.assertAlmostEqual(dd["delta"], 0.02, places=12)
        self.assertAlmostEqual(dd["ci95"][0], 0.02, places=12)
        self.assertAlmostEqual(dd["ci95"][1], 0.02, places=12)
        self.assertEqual(dd["se"], 0.0)
        self.assertEqual(dd["p_boot"], 0.0)                   # 所有重采样 Δ 都 > 0：min(1, 2·0)
        self.assertTrue(dd["sig"])
        lv = H.level_stats(R)
        self.assertEqual(lv["point"], 0.6)
        self.assertEqual(lv["ci95"], [0.6, 0.6])
        self.assertAlmostEqual(lv["seed_sd"], float(np.std([0.6, 0.61, 0.59], ddof=1)), places=12)
        ps = [0.01, 0.04, 0.03]
        self.assertEqual(list(holm(ps)), [0.03, 0.06, 0.06])          # 3·.01, 2·.04, max(.04, ·) → 还原到原顺序


class TestWindows(unittest.TestCase):
    def test_window_masks(self):
        rows = [("A", 20261101, 20261102, True), ("A", 20261114, 20261115, True), ("A", 20261115, 20261116, True),
                ("B", 20261110, 20261112, True), ("B", 20261114, 20261117, True), ("B", 20261120, 20261121, True),
                ("C", 20261113, 20261118, True), ("D", 20260810, 20260811, True), ("E", 20261120, 20261121, False)]
        n = len(rows)
        T = dict(camp=np.array([r[0] for r in rows]), grp=np.array([f"g{r[0]}" for r in rows]),
                 ua=np.arange(n), ub=np.arange(n) + 100, da=np.array([r[1] for r in rows]), db=np.array([r[2] for r in rows]),
                 sa=np.ones(n, int), sb=np.ones(n, int), is20=np.array([r[3] for r in rows]), y=np.array([i % 2 == 0 for i in range(n)]))
        W, diag = H.build_windows(T, np.array([0, 1]), np.array([5]))
        self.assertEqual([int(i) for i in W["L"]["idx"]], [5])                       # L = 原测试集的 ctr20 pair
        self.assertEqual([int(i) for i in W["X"]["idx"]], [3])                       # X 期 + 训练没见过的 campaign
        self.assertEqual([int(i) for i in W["XL"]["idx"]], [3, 5])
        self.assertEqual([int(i) for i in W["XS"]["idx"]], [4, 6])                   # 跨 1116 + 没见过的 campaign（含 test campaign 的跨期 pair）
        self.assertEqual([int(i) for i in W["Xin"]["idx"]], [0, 1])                  # 训练 campaign 的 X 期 pair = in-sample
        self.assertEqual([int(i) for i in W["ALL"]["idx"]], [3, 4, 5, 6])
        self.assertTrue(diag["L_equals_test_ctr20"])
        self.assertEqual(diag["n_test_campaigns_in_train"], 0)
        self.assertEqual(diag["Xin_in_train_pairs"], 2)


if __name__ == "__main__":
    res = unittest.main(exit=False, verbosity=2)
    print(f"EVAL_HARNESS_V2_TESTS_OK ran={res.result.testsRun} failures={len(res.result.failures)} errors={len(res.result.errors)}")
    sys.exit(0 if res.result.wasSuccessful() else 1)
