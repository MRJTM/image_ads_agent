#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CTR RM v5 数据/评测脚本的单测（纯合成数据：不读真实数据、不加载模型、不训练）。

覆盖（spec: shared_context/code_dev/20261208_1715_ctr_v5_data_split.md §2.4）：
  ctr20      两侧 show>=50 + 相对差 >= 0.2（含正好 0.2 的边界、略小于 0.2、show<50）
  window     日期边界 20261107 / 20261108 / 20261115 / 20261116；跨窗口 pair 返回 None（不进任何一侧）
  cross      同 country/date/inventory_type + 不同 campaign + 不同 url；per-unit cap（默认 9）
  split      10 unit 合成表 -> train/val/test_pairs.csv + split.json：列名、train_urls、窗口计数、丢弃数、
             window_shares（unit/pair 占比、URL 组成）
  iso        4 个指标的 mask：iso-inter 只收 url_a==url_b 且该 url ∉ train_urls；
             iso-cross 只收两侧 url 都 ∉ train_urls；非 ctr20 pair 一律不进指标
  metrics    已知分数下 4 个指标的点估计 == 暴力 AUC；bootstrap CI 含点估计；多 seed 取均值

跑：
  python3 code/reward/ctr/tests/test_v5_split.py -v
  （或 .venv/bin/python code/reward/ctr/tests/test_v5_split.py -v）
"""
import collections
import csv
import json
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.paths import REPO_ROOT  # noqa: E402
REPO = str(REPO_ROOT)

from code.data_process.data.feed_pull import build_pairs_cross as BC  # noqa: E402
from code.reward.ctr.eval import eval_harness_v5 as H  # noqa: E402
from code.reward.ctr.data import split_v5 as S  # noqa: E402

UNIT_HEADER = ("unit", "campaign_id", "aweme", "date", "show", "click", "country", "inventory_type",
               "external_url")
INTER_HEADER = ("campaign_id", "ua", "ub", "date_a", "date_b", "show_a", "show_b", "click_a", "click_b",
                "is_ctr20", "y_ctr20")

# 10 个合成 unit：覆盖 train(20261031) / val(20261108, 20261115) / test(20261116)
# ctr = .10/.20/.20/.30/.10/.20/.25/.10/.20/.30
SYN_UNITS = [
    # unit, campaign, url, date, show, click
    (0, "c1", "A", 20261031, 100, 10),
    (1, "c1", "A", 20261031, 100, 20),
    (2, "c2", "B", 20261031, 100, 20),
    (3, "c2", "B", 20261031, 100, 30),
    (4, "c3", "C", 20261108, 100, 10),
    (5, "c3", "C", 20261108, 100, 20),
    (6, "c4", "D", 20261115, 100, 25),
    (7, "c5", "E", 20261116, 100, 10),
    (8, "c5", "E", 20261116, 100, 20),
    (9, "c6", "F", 20261116, 100, 30),
]


def U(show, click, camp="c1", url="A", date=20261031, country="US", inv="11233001", aweme=None):
    return {"show": float(show), "click": float(click), "ctr": click / show, "campaign": camp, "url": url,
            "date": date, "country": country, "inv": inv, "aweme": aweme if aweme is not None else f"{camp}:{url}"}


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def syn_unit_rows():
    return [[i, c, f"aw{i}", d, float(sh), float(cl), "US", "11233001", u]
            for (i, c, u, d, sh, cl) in SYN_UNITS]


def ctr_of_unit(ua):
    row = SYN_UNITS[ua]
    return row[5] / row[4]


def brute_auc(y, d):
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    num = (d[pos][:, None] > d[neg][None, :]).sum() + 0.5 * (d[pos][:, None] == d[neg][None, :]).sum()
    return float(num / (len(pos) * len(neg)))


class TestRules(unittest.TestCase):
    def test_ctr20(self):
        # 边界：ctr .5 vs .625 -> 相对差正好 0.2（>= 判 True）
        self.assertTrue(BC.is_ctr20(U(80, 40), U(80, 50)))
        # 略小于 0.2
        self.assertFalse(BC.is_ctr20(U(80, 40), U(80, 49)))
        # 曝光正好 50 可以；49 不行
        self.assertTrue(BC.is_ctr20(U(50, 5), U(50, 10)))
        self.assertFalse(BC.is_ctr20(U(49, 5), U(50, 30)))
        # 相同 ctr 不是 ctr20
        self.assertFalse(BC.is_ctr20(U(100, 20), U(300, 60)))

    def test_window_boundaries(self):
        cases = {
            (20260809, 20261031): "train",
            (20261031, 20261107): "train",
            (20261107, 20261107): "train",
            (20261108, 20261108): "val",
            (20261108, 20261115): "val",
            (20261115, 20261115): "val",
            (20261116, 20261116): "test",
            (20261116, 20261129): "test",
            (20261107, 20261108): None,      # 跨 train/val
            (20261115, 20261116): None,      # 跨 val/test
            (20261001, 20261120): None,      # 跨 train/test
        }
        for (da, db), want in cases.items():
            self.assertEqual(BC.window_of(da, db), want, f"{da},{db}")
            # 两个脚本的规则必须一致（避免双重实现漂移）
            self.assertEqual(BC.window_of(da, db), S.window_of_pair(da, db), f"{da},{db}")

    def test_cross_eligibility(self):
        a = U(100, 10, camp="c1", url="A")
        self.assertTrue(BC.cross_eligible(a, U(100, 20, camp="c2", url="B")))
        self.assertFalse(BC.cross_eligible(a, U(100, 20, camp="c1", url="B")))   # 同 campaign
        self.assertFalse(BC.cross_eligible(a, U(100, 20, camp="c2", url="A")))   # 同 url
        self.assertFalse(BC.cross_eligible(a, U(100, 20, camp="c2", url="B", date=20261101)))
        self.assertFalse(BC.cross_eligible(a, U(100, 20, camp="c2", url="B", country="JP")))
        self.assertFalse(BC.cross_eligible(a, U(100, 20, camp="c2", url="B", inv="11180001")))

    def test_cross_same_aweme_excluded(self):
        """同 aweme 即使 campaign/url 都不同也不能配对（Kimi review 必修 1）。"""
        a = U(100, 10, camp="c1", url="A", aweme="awX")
        self.assertFalse(BC.cross_eligible(a, U(100, 20, camp="c2", url="B", aweme="awX")))
        self.assertTrue(BC.cross_eligible(a, U(100, 20, camp="c2", url="B", aweme="awY")))


class TestBuild(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="v5_build_")
        self.units_path = os.path.join(self.tmp, "units.csv")
        write_csv(self.units_path, UNIT_HEADER, syn_unit_rows())

    def test_build_cross(self):
        units = BC.load_units(self.units_path)
        rows, stats = BC.build(units, {"train": 1000, "val": 1000, "test": 1000}, max_per_unit=4, seed=0)
        # 1) 每行都是合法 cross，且标签与 ctr20 规则一致
        for r in rows:
            self.assertEqual(r["pair_type"], "cross")
            self.assertNotEqual(r["url_a"], r["url_b"])
            self.assertNotEqual(r["campaign_a"], r["campaign_b"])
            self.assertEqual(r["date_a"], r["date_b"])
            ca, cb = ctr_of_unit(r["ua"]), ctr_of_unit(r["ub"])
            want20 = BC.is_ctr20(U(100, ca * 100), U(100, cb * 100))
            self.assertEqual(r["is_ctr20"], int(want20))
            self.assertEqual(r["y_ctr20"], (1 if ca > cb else 0) if want20 else -1)
        # 2) per-unit cap
        deg = collections.Counter()
        for r in rows:
            deg[r["ua"]] += 1
            deg[r["ub"]] += 1
        self.assertLessEqual(max(deg.values()), 4)
        # 3) 20261031 组 4 个 unit（c1/A×2, c2/B×2）最多 2n=4 条；ctr20 3 条
        train = [r for r in rows if r["date_a"] == 20261031]
        self.assertEqual(len(train), 4)
        self.assertEqual(sum(r["is_ctr20"] for r in train), 3)
        # 4) 同 campaign 的 val 组（c3/C 两个 unit）不能出 cross
        self.assertEqual([r for r in rows if r["date_a"] == 20261108], [])
        # 5) test 组：c5/E × c6/F -> 2 条，都是 ctr20
        test = [r for r in rows if r["date_a"] == 20261116]
        self.assertEqual(len(test), 2)
        self.assertEqual(sum(r["is_ctr20"] for r in test), 2)
        self.assertEqual(stats["by_window"]["train"]["kept_ctr20"], 3)

    def test_target_and_cap(self):
        """target 小于 greedy 产出时按比例采样；cap 上限 = 2×unit 数。"""
        units = BC.load_units(self.units_path)
        rows, stats = BC.build(units, {"train": 2, "val": 0, "test": 1}, max_per_unit=4, seed=0)
        w = stats["by_window"]
        self.assertEqual(w["train"]["kept_ctr20"], 2)
        self.assertEqual(w["test"]["kept_ctr20"], 1)
        self.assertEqual(w["val"]["kept_ctr20"], 0)
        self.assertEqual(w["train"]["cap_max_pairs"], 2 * w["train"]["units"])
        # 采样后仍不超过 cap
        deg = collections.Counter()
        for r in rows:
            deg[r["ua"]] += 1
            deg[r["ub"]] += 1
        self.assertLessEqual(max(deg.values()), 4)

    def test_build_excludes_same_aweme(self):
        """两条 unit 只有 aweme 相同（campaign/url 都不同）时不能产出 cross pair。"""
        tmp = tempfile.mkdtemp(prefix="v5_aweme_")
        path = os.path.join(tmp, "units.csv")
        write_csv(path, UNIT_HEADER, [
            [0, "c1", "awX", 20261031, 100.0, 10.0, "US", "11233001", "A"],
            [1, "c2", "awX", 20261031, 100.0, 20.0, "US", "11233001", "B"],
            [2, "c3", "awY", 20261031, 100.0, 30.0, "US", "11233001", "C"],
        ])
        rows, stats = BC.build(BC.load_units(path), {"train": 10}, max_per_unit=9, seed=0)
        self.assertEqual(stats["emitted_pairs"], 2)          # 只有 0-2 / 1-2 合法
        for r in rows:
            self.assertNotEqual((r["ua"], r["ub"]), (0, 1))
            self.assertNotEqual((r["ua"], r["ub"]), (1, 0))

    def test_natural_cross(self):
        """natural 对照：全部 eligible ctr20、条数 == min(target, 候选数)、不做 per-unit cap。"""
        units = BC.load_units(self.units_path)
        rows, stats = BC.natural_cross(units, target=100, window="test", seed=0)
        self.assertTrue(all(r["is_ctr20"] == 1 for r in rows))
        self.assertEqual(len(rows), stats["emitted"])
        self.assertEqual(stats["emitted"], min(100, stats["candidate_pairs_total"]))
        # 候选只有 c5/E×c6/F 两条，全被抽到
        self.assertEqual(stats["candidate_pairs_total"], 2)
        self.assertEqual(len(rows), 2)
        # 全部 eligible（含 ctr20）都满足不同 campaign/url/aweme
        for r in rows:
            self.assertNotEqual(r["url_a"], r["url_b"])
            self.assertNotEqual(r["campaign_a"], r["campaign_b"])
        # 配额：多元超几何，sum(quota) == T；MC 验证每条候选入样概率严格等概率 = T/N
        rng = np.random.default_rng(0)
        counts, T = [3, 5, 2], 6
        N = sum(counts)
        draws = np.array([BC.hypergeom_quota(counts, T, rng) for _ in range(3000)])
        self.assertTrue((draws.sum(axis=1) == T).all())
        inc = draws.mean(axis=0) / np.array(counts, np.float64)   # 每组每条候选的入样概率
        self.assertTrue(np.allclose(inc, np.full(3, T / N), atol=0.03), inc)
        # 小组（2 条候选）也能被抽到：旧最大余数法会给它结构性配额 0
        self.assertGreater(int((draws[:, 2] > 0).sum()), 500)
        self.assertEqual(BC.hypergeom_quota([0, 0, 0], 6, rng), [0, 0, 0])


class TestSplit(unittest.TestCase):
    def test_split_end_to_end(self):
        tmp = tempfile.mkdtemp(prefix="v5_split_")
        units_path = os.path.join(tmp, "units.csv")
        write_csv(units_path, UNIT_HEADER, syn_unit_rows())
        units = BC.load_units(units_path)
        cross_rows, _ = BC.build(units, {"train": 1000, "val": 1000, "test": 1000}, max_per_unit=4, seed=0)
        cross_path = os.path.join(tmp, "cross.csv")
        BC.write_pairs(cross_path, cross_rows)

        # inter pair：同 campaign 同 url（跨窗口 pair 的丢弃逻辑单独在 test_cross_window_dropped 里测）
        inter = [(0, 1, 20261031, 20261031), (2, 3, 20261031, 20261031), (4, 5, 20261108, 20261108),
                 (7, 8, 20261116, 20261116)]
        irows = []
        for ua, ub, da, db in inter:
            ca, cb = ctr_of_unit(ua), ctr_of_unit(ub)
            irows.append([SYN_UNITS[ua][1], ua, ub, da, db, 100.0, 100.0, round(ca * 100), round(cb * 100),
                          1, 1 if ca > cb else 0])
        inter_path = os.path.join(tmp, "inter.csv")
        write_csv(inter_path, INTER_HEADER, irows)

        out = os.path.join(tmp, "v5")
        stats = S.build_split(units_path, inter_path, cross_path, out)
        with open(os.path.join(out, "split.json"), encoding="utf-8") as f:
            split = json.load(f)

        # 列名（冻结接口）
        for w in ("train", "val", "test"):
            with open(os.path.join(out, f"{w}_pairs.csv"), newline="", encoding="utf-8") as f:
                self.assertEqual(tuple(next(csv.reader(f))), S.PAIR_COLS)
        # train_urls
        self.assertEqual(split["train_urls"], ["A", "B"])
        # 窗口计数
        self.assertEqual(split["windows"]["train"],
                         {"n_pairs": 6, "n_ctr20_inter": 2, "n_ctr20_cross": 3, "n_urls": 2, "n_seen_urls": 2})
        self.assertEqual(split["windows"]["val"],
                         {"n_pairs": 1, "n_ctr20_inter": 1, "n_ctr20_cross": 0, "n_urls": 1, "n_seen_urls": 0})
        self.assertEqual(split["windows"]["test"],
                         {"n_pairs": 3, "n_ctr20_inter": 1, "n_ctr20_cross": 2, "n_urls": 2, "n_seen_urls": 0})
        self.assertEqual(split["dropped_cross_window"], {})
        self.assertEqual(stats["n_train_urls"], 2)
        # window_shares：unit 4/3/3，pair 6/1/3（inter-only 2/1/1）
        sh = split["window_shares"]
        self.assertEqual({w: sh[w]["n_units"] for w in ("train", "val", "test")},
                         {"train": 4, "val": 3, "test": 3})
        self.assertEqual({w: sh[w]["n_pairs"] for w in ("train", "val", "test")},
                         {"train": 6, "val": 1, "test": 3})
        self.assertEqual({w: round(sh[w]["unit_share"], 4) for w in ("train", "val", "test")},
                         {"train": 0.4, "val": 0.3, "test": 0.3})
        self.assertEqual({w: round(sh[w]["pair_share"], 4) for w in ("train", "val", "test")},
                         {"train": 0.6, "val": 0.1, "test": 0.3})
        self.assertEqual({w: round(sh[w]["pair_share_inter_only"], 4) for w in ("train", "val", "test")},
                         {"train": 0.5, "val": 0.25, "test": 0.25})
        # URL 组成：train 的 A/B 在 train_urls，val 的 C 与 test 的 E/F 都是 unseen
        self.assertEqual(sh["train"]["pair_url_cov"]["both_seen"], 6)
        self.assertEqual(sh["val"]["n_unseen_urls"], 1)
        self.assertEqual(sh["val"]["pair_url_cov"]["both_unseen"], 1)
        self.assertEqual(sh["test"]["n_unseen_urls"], 2)
        self.assertEqual(sh["test"]["pair_url_cov"]["both_unseen"], 3)
        # 每行窗口与日期一致
        for w in ("train", "val", "test"):
            with open(os.path.join(out, f"{w}_pairs.csv"), newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    self.assertEqual(S.window_of_pair(r["date_a"], r["date_b"]), w)
                    self.assertIn(r["pair_type"], ("inter", "cross"))

    def test_cross_window_dropped(self):
        """一侧早一侧晚的 pair（含跨 train/val、val/test）一律不进任何窗口。"""
        base = {"pair_type": "inter", "ua": 0, "ub": 1, "url_a": "A", "url_b": "A",
                "campaign_a": "c1", "campaign_b": "c1", "show_a": "100", "show_b": "100",
                "click_a": "10", "click_b": "20", "is_ctr20": 1, "y_ctr20": 0}
        rows = [{**base, "date_a": 20261031, "date_b": 20261031},
                {**base, "date_a": 20261108, "date_b": 20261115},
                {**base, "date_a": 20261116, "date_b": 20261129},
                {**base, "date_a": 20261031, "date_b": 20261108, "pair_type": "cross"},
                {**base, "date_a": 20261115, "date_b": 20261116, "pair_type": "cross"}]
        by, dropped = S.split_rows(rows)
        self.assertEqual({w: len(by[w]) for w in ("train", "val", "test")},
                         {"train": 1, "val": 1, "test": 1})
        self.assertEqual(dropped, {"cross": 2})


class TestEval(unittest.TestCase):
    """手工构造的 split：train_urls={A,B}；test 里 inter/cross/iso 四种组合各放一对。"""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="v5_eval_")
        # unit -> ctr（score = ctr 时应当 AUC=1）
        ctr = {0: 0.10, 1: 0.20, 2: 0.10, 3: 0.20, 4: 0.10, 5: 0.20, 6: 0.10, 7: 0.20, 8: 0.30}
        self.scores = np.zeros(9 + 1)
        for k, v in ctr.items():
            self.scores[k] = v
        # 行：pair_type,ua,ub,url_a,url_b,campaign_a,campaign_b,date_a,date_b,is_ctr20,y_ctr20
        # 每个指标子集都要两类都有（否则 AUC 无定义）；A/B 在 train_urls 里，E/F 不在。
        rows = [
            ("inter", 0, 1, "A", "A", "c1", "c1", 20261116, 20261116, 1, 0),   # A seen -> 不进 iso
            ("inter", 1, 0, "A", "A", "c1", "c1", 20261116, 20261116, 1, 1),   # A seen -> 不进 iso
            ("inter", 2, 3, "E", "E", "c2", "c2", 20261116, 20261116, 1, 0),   # E unseen -> iso-inter
            ("inter", 3, 2, "E", "E", "c2", "c2", 20261116, 20261116, 1, 1),   # E unseen -> iso-inter
            ("cross", 4, 5, "E", "F", "c3", "c4", 20261116, 20261116, 1, 0),   # 两侧 unseen -> iso-cross
            ("cross", 5, 4, "F", "E", "c4", "c3", 20261116, 20261116, 1, 1),   # 两侧 unseen -> iso-cross
            ("cross", 6, 7, "A", "E", "c5", "c6", 20261116, 20261116, 1, 0),   # 一 seen -> 只进 cross
            ("cross", 7, 6, "E", "A", "c6", "c5", 20261116, 20261116, 1, 1),   # 一 seen -> 只进 cross
            ("cross", 0, 2, "A", "E", "c1", "c2", 20261116, 20261116, 0, -1),  # 非 ctr20 -> 任何指标都不进
        ]
        hdr = ["pair_type", "ua", "ub", "url_a", "url_b", "campaign_a", "campaign_b", "date_a", "date_b",
               "is_ctr20", "y_ctr20"]
        write_csv(os.path.join(self.tmp, "train_pairs.csv"), hdr,
                  [["inter", 0, 1, "A", "A", "c1", "c1", 20261031, 20261031, 1, 0]])
        write_csv(os.path.join(self.tmp, "val_pairs.csv"), hdr, [])
        write_csv(os.path.join(self.tmp, "test_pairs.csv"), hdr, [list(r) for r in rows])
        with open(os.path.join(self.tmp, "split.json"), "w", encoding="utf-8") as f:
            json.dump({"train_urls": ["A", "B"],
                       "files": {"train": "train_pairs.csv", "val": "val_pairs.csv", "test": "test_pairs.csv"},
                       "windows": {}}, f)

    def _masks(self):
        _, train_urls, wins = H.load_split(self.tmp)
        return wins["test"], H.metric_masks(wins["test"], train_urls)

    def test_iso_masks(self):
        win, m = self._masks()
        sel = {k: np.flatnonzero(v).tolist() for k, v in m.items()}
        self.assertEqual(sel["inter_auc"], [0, 1, 2, 3])        # 非 ctr20 的最后一行被排除
        self.assertEqual(sel["iso_inter_auc"], [2, 3])         # 只有 E 的这两对
        self.assertEqual(sel["cross_auc"], [4, 5, 6, 7])
        self.assertEqual(sel["iso_cross_auc"], [4, 5])         # A/E 混的不算

    def test_strict_iso_masks(self):
        """strict_iso：URL 规范化（去 query/fragment、host 小写、去 www./尾部 /）后再判 seen/same。"""
        train_raw = {"https://ex.com/a"}                       # 原始串
        rows = [
            # (type, url_a, url_b, is20)
            ("inter", "https://www.Ex.com/a/?utm=1", "https://www.Ex.com/a/?utm=1", True),   # 主 iso 收录（原始串未见过），strict 排除
            ("inter", "https://ex.com/e#x", "https://ex.com/e#x", True),                     # strict 收录
            ("cross", "https://ex.com/e", "https://ex.com/f", True),                         # strict 收录
            ("cross", "https://www.Ex.com/a", "https://ex.com/f", True),                     # a 规范化后见过 -> strict 排除
            ("cross", "https://ex.com/e?utm=1", "https://ex.com/e", True),                   # 规范化后同一落地页 -> strict 排除
            ("inter", "", "", True),                                                          # 空 URL 谁都不收
            ("inter", "https://ex.com/g", "https://ex.com/g", False),                         # 非 ctr20 不收
        ]
        n = len(rows)
        win = {"n": n,
               "type": np.array([r[0] for r in rows], dtype=object),
               "url_a": np.array([r[1] for r in rows], dtype=object),
               "url_b": np.array([r[2] for r in rows], dtype=object),
               "is20": np.array([r[3] for r in rows], dtype=bool),
               "y": np.ones(n, dtype=bool)}
        m = H.metric_masks(win, train_raw)
        sel = {k: np.flatnonzero(v).tolist() for k, v in m.items()}
        self.assertEqual(sel["iso_inter_auc"], [0, 1])
        self.assertEqual(sel["strict_iso_inter_auc"], [1])
        self.assertEqual(sel["iso_cross_auc"], [2, 3, 4])
        self.assertEqual(sel["strict_iso_cross_auc"], [2])
        # 规范化函数的直接用例
        self.assertEqual(H.normalize_url("HTTPS://WWW.Ex.COM/A/?q=1#h"), "https://ex.com/A")
        self.assertEqual(H.normalize_url("  https://ex.com/a/  "), "https://ex.com/a")
        self.assertEqual(H.normalize_url(""), "")
        self.assertEqual(H.normalize_url("ex.com/a/"), "ex.com/a")
        self.assertEqual(H.normalize_url("https://ex.com/"), "https://ex.com")

    def test_metric_values(self):
        win, m = self._masks()
        for metric, want in (("inter_auc", 4), ("iso_inter_auc", 2), ("cross_auc", 4), ("iso_cross_auc", 2)):
            idx = np.flatnonzero(m[metric])
            self.assertEqual(len(idx), want, metric)
            brute = brute_auc(win["y"][idx], self.scores[win["ua"][idx]] - self.scores[win["ub"][idx]])
            got = H.eval_window(win, metric, m[metric], {"0": self.scores}, B=0, seed=0, cluster="url_a")
            self.assertAlmostEqual(got["point"], brute, places=12, msg=metric)
            self.assertAlmostEqual(got["point"], 1.0, places=12, msg=metric)   # score=ctr -> 全对

    def test_auc_ties_half(self):
        """同分 pair 记 0.5（正面覆盖 ties 逻辑，不只靠暴力 AUC 对照）。"""
        p = H._prep(np.array([True, False, True, False]), np.array([0.0, 0.0, 1.0, 1.0]))
        self.assertAlmostEqual(H._auc_rows(np.ones((1, 4)), p)[0], 0.5, places=12)
        # 一正一负同分（0.5）+ 一正高于负（1.0）=> 1.5/2
        p2 = H._prep(np.array([True, False, True]), np.array([0.0, 0.0, 1.0]))
        self.assertAlmostEqual(H._auc_rows(np.ones((1, 3)), p2)[0], 0.75, places=12)
        # 全部同分 => 0.5
        p3 = H._prep(np.array([True, False, True, False]), np.ones(4))
        self.assertAlmostEqual(H._auc_rows(np.ones((1, 4)), p3)[0], 0.5, places=12)

    def test_missing_unit_out_of_range(self):
        """缺分数：val/test 部分缺、全缺都 AssertionError；只有 train 全缺才 skipped（不再 IndexError）。"""
        win = {"n": 2, "type": np.array(["inter", "inter"], dtype=object),
               "ua": np.array([0, 99]), "ub": np.array([1, 2]),
               "url_a": np.array(["A", "A"], dtype=object), "url_b": np.array(["A", "A"], dtype=object),
               "is20": np.array([True, True]), "y": np.array([True, False])}
        mask = np.array([True, True])
        sa = {"0": np.array([0.1, 0.2, 0.3])}
        for window in ("val", "test"):
            with self.assertRaises(AssertionError, msg=window):
                H.eval_window(win, "inter_auc", mask, sa, B=0, seed=0, cluster="two_way", window=window)
        win2 = {**win, "ua": np.array([99, 98]), "ub": np.array([97, 96])}
        got = H.eval_window(win2, "inter_auc", mask, sa, B=0, seed=0, cluster="two_way", window="train")
        self.assertIsNone(got["point"])
        self.assertIn("skipped", got)
        # val/test 全缺也必须报错，不能静默跳过
        for window in ("val", "test"):
            with self.assertRaises(AssertionError, msg=window):
                H.eval_window(win2, "inter_auc", mask, sa, B=0, seed=0, cluster="two_way", window=window)
        # 多 seed 时只有一个 seed 缺分也要报错
        with self.assertRaises(AssertionError):
            H.eval_window(win, "inter_auc", mask, {"0": sa["0"], "1": sa["0"]}, B=0, seed=0,
                          cluster="two_way", window="train")

    def test_load_scores_rejects_bad_input(self):
        """load_scores：负 unit（会静默写数组末尾）与 NaN/Inf 分数必须报错。"""
        tmp = tempfile.mkdtemp(prefix="v5_scores_")
        bad_unit = os.path.join(tmp, "scores_seed1.npz")
        np.savez(bad_unit, unit=np.array([0, -1]), score=np.array([0.1, 0.2]))
        with self.assertRaises(AssertionError):
            H.load_scores([bad_unit])
        bad_score = os.path.join(tmp, "scores_seed2.npz")
        np.savez(bad_score, unit=np.array([0, 1]), score=np.array([0.1, np.nan]))
        with self.assertRaises(AssertionError):
            H.load_scores([bad_score])
        bad_inf = os.path.join(tmp, "scores_seed3.npz")
        np.savez(bad_inf, unit=np.array([0, 1]), score=np.array([0.1, np.inf]))
        with self.assertRaises(AssertionError):
            H.load_scores([bad_inf])

    def test_read_pairs_rejects_bad_y(self):
        """read_pairs：is_ctr20=1 但 y_ctr20 不是 0/1（例如 -1）必须报错。"""
        tmp = tempfile.mkdtemp(prefix="v5_pairs_")
        p = os.path.join(tmp, "bad_pairs.csv")
        write_csv(p, ["pair_type", "ua", "ub", "url_a", "url_b", "campaign_a", "campaign_b",
                      "date_a", "date_b", "show_a", "show_b", "click_a", "click_b", "is_ctr20", "y_ctr20"],
                  [["inter", 0, 1, "A", "A", "c1", "c1", 20261031, 20261031, 100, 100, 10, 20, 1, -1]])
        with self.assertRaises(AssertionError):
            H.read_pairs(p)

    def test_two_way_orientation_invariance(self):
        """cross 的 A/B 随机定向对调：two_way 点估计与 CI 都不变；url_a 单侧口径 CI 会变。"""
        # 直接构造够大的 cross 窗口：12×12 个 URL 簇、400 条带噪声的 pair，
        # 避免小样本下 CI 退化成 [0,1] 而看不出单侧口径的定向依赖。
        rng = np.random.default_rng(7)
        n = 400
        scores = rng.random(1200)
        ua = rng.integers(0, 1200, n)
        ub = (ua + rng.integers(1, 1200, n)) % 1200
        y = (scores[ua] > scores[ub]) ^ (rng.random(n) < 0.2)
        url_a = np.array([f"a{i}" for i in rng.integers(0, 12, n)], dtype=object)
        url_b = np.array([f"b{i}" for i in rng.integers(0, 12, n)], dtype=object)
        win = {"n": n, "type": np.array(["cross"] * n, dtype=object),
               "ua": ua, "ub": ub, "url_a": url_a, "url_b": url_b,
               "is20": np.ones(n, dtype=bool), "y": y}
        swapped = dict(win)
        swapped["url_a"], swapped["url_b"] = win["url_b"], win["url_a"]
        mask = np.ones(n, dtype=bool)
        sa = {"0": scores}
        B = 500
        r1 = H.eval_window(win, "cross_auc", mask, sa, B=B, seed=0, cluster="two_way")
        r2 = H.eval_window(swapped, "cross_auc", mask, sa, B=B, seed=0, cluster="two_way")
        self.assertAlmostEqual(r1["point"], r2["point"], places=12)
        self.assertEqual(r1["ci95"], r2["ci95"])                      # 定向不变
        self.assertEqual(r1["n_clusters"], r1["n_clusters_b"])
        a1 = H.eval_window(win, "cross_auc", mask, sa, B=B, seed=0, cluster="url_a")
        a2 = H.eval_window(swapped, "cross_auc", mask, sa, B=B, seed=0, cluster="url_a")
        self.assertAlmostEqual(a1["point"], a2["point"], places=12)   # 点估计与 URL 无关
        self.assertNotEqual(a1["ci95"], a2["ci95"])                   # 单侧聚类依赖定向

    def test_dyadic_orientation_invariance(self):
        """dyadic：整列翻转（A/B 互换 + y 取反）点估计与 CI 必须 bit 级相同；且比 two_way 窄。"""
        rng = np.random.default_rng(7)
        n = 400
        scores = rng.random(1200)
        ua = rng.integers(0, 1200, n)
        ub = (ua + rng.integers(1, 1200, n)) % 1200
        y = (scores[ua] > scores[ub]) ^ (rng.random(n) < 0.2)
        url_a = np.array([f"a{i}" for i in rng.integers(0, 12, n)], dtype=object)
        url_b = np.array([f"b{i}" for i in rng.integers(0, 12, n)], dtype=object)
        win = {"n": n, "type": np.array(["cross"] * n, dtype=object),
               "ua": ua, "ub": ub, "url_a": url_a, "url_b": url_b,
               "is20": np.ones(n, dtype=bool), "y": y}
        swapped = {**win, "ua": win["ub"], "ub": win["ua"],
                   "url_a": win["url_b"], "url_b": win["url_a"], "y": ~win["y"]}
        mask, sa, B = np.ones(n, dtype=bool), {"0": scores}, 500
        r1 = H.eval_window(win, "cross_auc", mask, sa, B=B, seed=0, cluster="dyadic")
        r2 = H.eval_window(swapped, "cross_auc", mask, sa, B=B, seed=0, cluster="dyadic")
        self.assertEqual(r1["point"], r2["point"])          # bit 级
        self.assertEqual(r1["ci95"], r2["ci95"])
        self.assertEqual(r1["se_boot"], r2["se_boot"])
        self.assertEqual(r1["n_clusters"], r1["n_clusters_b"])   # 两侧同一词表
        tw = H.eval_window(win, "cross_auc", mask, sa, B=B, seed=0, cluster="two_way")
        self.assertLess(r1["se_boot"], tw["se_boot"])           # 去 inner 重采样 -> 更窄

    def test_dyadic_inter(self):
        """inter-only：dyadic 退化为单 URL 池，点估计 == 暴力 AUC。"""
        win, m = self._masks()
        idx = np.flatnonzero(m["inter_auc"])
        brute = brute_auc(win["y"][idx], self.scores[win["ua"][idx]] - self.scores[win["ub"][idx]])
        got = H.eval_window(win, "inter_auc", m["inter_auc"], {"0": self.scores}, B=50, seed=0, cluster="dyadic")
        self.assertAlmostEqual(got["point"], brute, places=12)
        self.assertEqual(got["n_clusters"], 2)                 # A、E 两个 URL
        self.assertLessEqual(got["ci95"][0], got["point"] + 1e-12)
        self.assertGreaterEqual(got["ci95"][1], got["point"] - 1e-12)

    def test_reversed_scores(self):
        win, m = self._masks()
        got = H.eval_window(win, "inter_auc", m["inter_auc"], {"0": -self.scores}, B=0, seed=0, cluster="url_a")
        self.assertAlmostEqual(got["point"], 0.0, places=12)

    def test_bootstrap_and_multiseed(self):
        win, m = self._masks()
        sa = {"42": self.scores, "43": self.scores}
        got = H.eval_window(win, "inter_auc", m["inter_auc"], sa, B=50, seed=0, cluster="url_a")
        self.assertAlmostEqual(got["point"], 1.0, places=12)      # seed 均值
        self.assertEqual(sorted(got["per_seed"]), ["42", "43"])
        self.assertAlmostEqual(got["seed_sd"], 0.0)
        lo, hi = got["ci95"]
        self.assertLessEqual(lo, got["point"] + 1e-12)
        self.assertGreaterEqual(hi, got["point"] - 1e-12)
        # urlpair 聚类也能跑通，且点估计不变
        got2 = H.eval_window(win, "inter_auc", m["inter_auc"], {"0": self.scores}, B=20, seed=0, cluster="urlpair")
        self.assertAlmostEqual(got2["point"], 1.0, places=12)

    def test_full_pipeline_json(self):
        """端到端：scores npz -> eval_v5.json 的 4 个 test 指标。"""
        npz = os.path.join(self.tmp, "scores_test_s42.npz")
        np.savez(npz, unit=np.arange(len(self.scores)), score=self.scores)
        argv = sys.argv
        try:
            sys.argv = ["eval_harness_v5.py", "--split-dir", self.tmp, "--scores", npz,
                        "--out", os.path.join(self.tmp, "eval_v5.json"), "--B", "20"]
            H.main()
        finally:
            sys.argv = argv
        E = json.load(open(os.path.join(self.tmp, "eval_v5.json"), encoding="utf-8"))
        self.assertEqual(E["meta"]["seeds"], [42])
        for metric in ("inter_auc", "cross_auc", "iso_inter_auc", "iso_cross_auc"):
            self.assertAlmostEqual(E["summary"]["test"][metric], 1.0, places=12, msg=metric)
            self.assertEqual(len(E["metrics"]["test"][metric]["ci95"]), 2)
        self.assertEqual(sorted(E["metrics"]["train"]), ["cross_auc", "inter_auc"])


if __name__ == "__main__":
    unittest.main(verbosity=2)