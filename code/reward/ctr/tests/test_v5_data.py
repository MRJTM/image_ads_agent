#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CTR RM v5 数据层 / 评测口径单测（合成小数据 v5_synth.py：不读真实数据、不联网、不用 GPU）。

覆盖：冻结接口的 split 读取；id 词表只由 train 统计、缺失 / 未见取值 → 默认行 0；token 缓存（pad=0 靠 len 掩码、
special 丢弃、截断）与路径 C 词表；safetensors bf16 读取；isq 权重；inter:cross 1:1 采样；步数；AUC 与暴力枚举一致；
metric_aucs 与 eval_harness_v5 同口径；scores 落盘对齐（unit ↔ score 一一对应、harness 认得）；三臂 × 五种文本开关；
各条路径到底依赖哪些文件（B 不需要 token 缓存 / Qwen 权重，A 都需要）。

跑法：.venv/bin/python code/reward/ctr/tests/run_v5_tests.py -v   （与 test_v5_model.py 同进程，torch 只 import 一次）
      或 .venv/bin/python code/reward/ctr/tests/test_v5_data.py -v
"""
import collections
import csv
import json
import math
import os
import shutil
import sys
import unittest
import unittest.mock
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CTR_PLAN = os.path.dirname(HERE)
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.data import dataset_v5 as DS  # noqa: E402
from code.reward.ctr.eval import eval_harness_v5 as H  # noqa: E402
from code.reward.ctr.tests import v5_synth as SY  # noqa: E402

EXP_TEXT = {"A+B": (True, True, False), "A": (False, True, False), "B": (True, False, False), "C+B": (True, True, True),
            "C": (False, True, True)}          # text → (句子级, token 级, 从零训表)
COUNT_KEY = {"inter_auc": "n_ctr20_inter", "cross_auc": "n_ctr20_cross", "iso_inter_auc": "n_iso_inter",
             "iso_cross_auc": "n_iso_cross"}
torch = None                                   # setUpClass 里才 import（dataset_v5 顶层不依赖 torch；只有取张量的用例要它）


def brute_auc(y, d):
    """O(n_pos × n_neg) 直接数：AUC = (#[d_pos > d_neg] + 0.5·#[d_pos == d_neg]) / (n_pos·n_neg)；单类 → NaN。"""
    y = np.asarray(y, bool).reshape(-1)
    d = np.asarray(d, np.float64).reshape(-1)
    if not y.any() or y.all():
        return float("nan")
    gt = (d[y][:, None] > d[~y][None, :]).sum()
    eq = (d[y][:, None] == d[~y][None, :]).sum()
    return float((gt + 0.5 * eq) / (int(y.sum()) * int((~y).sum())))


def _read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def seen_mask(urls, train_urls):
    return np.fromiter((u in train_urls for u in list(urls)), bool, len(urls))


def D0_title(D):
    """features=False 的 V5Data → 只把 title 矩阵装出来（不碰别的特征）。"""
    return DS.build_title_matrix(DS.load_npz_dict(D.paths["title"], 1), D.units.titles)[0]


def feat_path(S, name):
    return os.path.join(S["data_dir"], "feature", name)


class TestData(SY.SynthBase, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.D0 = SY.make_data(cls.S, features=False)       # 只读 unit / pair 表 + id 词表（不装特征；这一步不需要 torch）
        global torch
        torch = DS._torch()
        torch.set_num_threads(4)

    def _write_csv(self, name, header, rows):
        p = os.path.join(self.tmp, name)
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        return p

    # ---------------------------------------------------------------- split：冻结接口
    def test_split_layout_frozen_interface(self):
        S, n = self.S, len(self.S["units"])
        sj = DS.load_split_json(S["split_dir"])
        self.assertTrue(sj["train_urls"] and sj["files"])
        T = {}
        for w in DS.SPLITS:
            p = os.path.join(S["split_dir"], sj["files"][w])
            with open(p, encoding="utf-8") as f:
                self.assertEqual(next(csv.reader(f)), list(DS.PAIR_COLS), w)      # 15 列、按列名读
            T[w] = DS.load_pairs(p, n_units=n)
            self.assertEqual(T[w].path, p)
            self.assertEqual(len(T[w]), len(_read(p).splitlines()) - 1)
        for w, T_ in T.items():
            i = T_.ptype == DS.INTER
            self.assertEqual(set(T_.ptype.tolist()), {DS.INTER, DS.CROSS}, w)
            self.assertTrue((T_.camp_a[i] == T_.camp_b[i]).all() and (T_.url_a[i] == T_.url_b[i]).all(), w)       # inter
            self.assertTrue((T_.camp_a[~i] != T_.camp_b[~i]).all() and (T_.url_a[~i] != T_.url_b[~i]).all(), w)  # cross
            self.assertTrue((T_.y[~T_.is20] == -1).all() and set(T_.y[T_.is20].tolist()) == {0, 1}, w)
            self.assertGreaterEqual(int(T_.ua.min()), 0)
            self.assertLess(int(T_.ub.max()), n)
        tr_c = set(T["train"].camp_a.tolist()) | set(T["train"].camp_b.tolist())
        for w in ("val", "test"):                                    # 时间外推：val/test 的 campaign 都是新的
            self.assertFalse(tr_c & (set(T[w].camp_a.tolist()) | set(T[w].camp_b.tolist())), w)
            T_ = T[w]                                               # 评测窗口：两类 pair、iso 两项都有正负样本
            is20, inter, y = T_.is20, T_.ptype == DS.INTER, T_.y == 1
            sa, sb = seen_mask(T_.url_a, sj["train_urls"]), seen_mask(T_.url_b, sj["train_urls"])
            same = T_.url_a == T_.url_b
            mi, mc = is20 & inter & same & ~sa, is20 & ~inter & ~same & ~sa & ~sb
            for name, m in (("inter", is20 & inter), ("cross", is20 & ~inter), ("iso_inter", mi), ("iso_cross", mc)):
                self.assertGreater(int(m.sum()), 5, (w, name))
                self.assertTrue(y[m].any() and (~y[m]).any(), (w, name))
            self.assertTrue(sa.any() and (~sa).any())               # 窗口里既有见过的 url 也有没见过的

    # ---------------------------------------------------------------- unit 表 / id 词表
    def test_units_and_id_vocab_train_only_default_row(self):
        U, D0 = self.S["units"], self.D0
        j = {f: i for i, f in enumerate(D0.id_fields)}
        self.assertEqual(tuple(D0.id_fields), DS.ID_FIELDS)                      # spec §3.1 的 14 个字段，文本字段不当 id
        self.assertFalse({"advertiser_name", "advertiser_brand_name"} & set(D0.id_fields))
        self.assertEqual((D0.id_ix.shape, D0.id_ix.dtype), ((len(U), len(DS.ID_FIELDS)), np.int64))
        self.assertEqual(D0.awemes, sorted({u["aweme"] for u in U}))
        np.testing.assert_array_equal(D0.u_aw, [D0.awemes.index(u["aweme"]) for u in U])
        for w in DS.SPLITS:
            T = D0.pairs[w]
            np.testing.assert_array_equal(getattr(D0, w + "_units"), np.unique(np.concatenate([T.ua, T.ub])))
        self.assertEqual(D0.train_urls, set(self.S["seen_urls"]))
        for raw, want in (("__NULL__", ""), ("  x ", "x"), (None, ""), ("nan", ""), ("0", "0"), ("US", "US")):
            self.assertEqual(DS.norm_id(raw), want, raw)
        # 词表 = train pair 引用到的 unit 的取值；id 从 1 起、频次降序
        raw = D0.units.raw
        for f in D0.id_fields:
            cnt = collections.Counter(raw[f][i] for i in D0.train_units.tolist())
            self.assertEqual(list(D0.vocab[f]), [k for k, c in cnt.most_common() if k], f)
            self.assertEqual(sorted(D0.vocab[f].values()), list(range(1, D0.cards[f] + 1)), f)
            self.assertEqual(D0.dims[f], DS.emb_dim(D0.cards[f]), f)
        # 缺失（__NULL__）与没见过的取值（val/test 的 campaign / creative / aweme）→ 下标 0（默认向量那一行）
        miss = np.flatnonzero([u["l1_vertical_tag"] == "__NULL__" for u in U])
        self.assertGreater(len(miss), 3)
        for f in ("l1_vertical_tag", "l2_vertical_tag", "l3_vertical_tag", "l4_vertical_tag"):
            self.assertEqual(int(D0.id_ix[miss, j[f]].max()), 0, f)
            self.assertGreater(int((D0.id_ix[D0.train_units, j[f]] > 0).sum()), 0, f)   # train 里也有非缺失的取值
            self.assertNotIn("", D0.vocab[f])
        for f in ("campaign_id", "creative_id", "aweme"):
            self.assertTrue((D0.id_ix[D0.train_units, j[f]] > 0).all(), f)
            for w in ("val", "test"):
                self.assertEqual(int(D0.id_ix[getattr(D0, w + "_units"), j[f]].max()), 0, (f, w))
            self.assertEqual(D0.cards[f], len({U[i][f] for i in D0.train_units.tolist()}), f)
        X = DS.encode_ids(D0.units, D0.vocab, ("aweme", "country"))              # 换个字段顺序只是换列
        np.testing.assert_array_equal(X[:, 0], D0.id_ix[:, j["aweme"]])
        np.testing.assert_array_equal(X[:, 1], D0.id_ix[:, j["country"]])
        self.assertEqual([k for k, v in D0.need.items() if v], ["vision", "title", "plan_sent", "plan_tok"])   # need = 开关要求的分支（默认 ocr=False）
        self.assertTrue(all(getattr(D0, k) is None for k in                      # features=False：什么特征都不装
                            ("vision", "title", "plan_sent", "ocr_sent", "plan_tok", "ocr_tok", "tok_table", "n_img")))

    def test_id_min_freq_and_emb_dim(self):
        D0 = self.D0
        D2 = SY.make_data(self.S, features=False, id_min_freq=2)
        j = {f: i for i, f in enumerate(D0.id_fields)}
        raw, cnt = D0.units.raw, {}
        for f in D0.id_fields:
            cnt[f] = collections.Counter(raw[f][i] for i in D0.train_units.tolist())
            self.assertEqual(list(D2.vocab[f]), [k for k, c in cnt[f].most_common() if k and c >= 2], f)
            self.assertLessEqual(D2.cards[f], D0.cards[f])
        singles = [f for f in D0.id_fields if any(c == 1 for k, c in cnt[f].items() if k)]
        self.assertTrue(singles)
        for f in singles[:3]:
            rows = [i for i in D0.train_units.tolist() if raw[f][i] and cnt[f][raw[f][i]] == 1]
            self.assertGreater(len(rows), 0, f)
            self.assertTrue((D0.id_ix[rows, j[f]] > 0).all() and (D2.id_ix[rows, j[f]] == 0).all(), f)
        self.assertEqual(D2.dims, {f: DS.emb_dim(D2.cards[f]) for f in D0.id_fields})
        for card, d in ((0, 1), (1, 1), (2, 1), (3, 2), (4, 2), (8, 3), (9, 3), (10, 3), (15, 4), (16, 4), (17, 4),
                        (52, 7), (53, 7), (156, 12), (255, 16), (256, 16), (10516, 16), (10 ** 7, 16)):
            self.assertEqual(DS.emb_dim(card), d, card)

    # ---------------------------------------------------------------- token 缓存 / 路径 C 词表
    def test_token_cache_content(self):
        S = self.S
        tk = SY.FakeTokenizer()
        c = DS.load_token_cache(S["tokens"])
        A = S["awemes"]
        self.assertEqual(list(c["aweme"]), A)                                   # 升序（load 时按 aweme 查行号）
        self.assertEqual((c["plan_ids"].shape, c["ocr_ids"].shape), ((len(A), DS.MAX_TOKENS), (len(A), DS.MAX_TOKENS)))
        self.assertEqual((c["plan_ids"].dtype, c["plan_len"].dtype), (np.int32, np.int16))
        meta = json.loads(_read(S["tokens"] + ".meta.json"))
        self.assertEqual(meta["special_ids"], [SY.SPECIAL_ID])
        pl, ol = c["plan_len"].astype(int), c["ocr_len"].astype(int)
        n_img = {a: len({k[1] for k in S["ocr_text"] if k[0] == a}) for a in A}
        for i, a in enumerate(A):
            ref = [t for t in tk.encode(S["plan_text"][a]).ids if t != SY.SPECIAL_ID]
            self.assertEqual(pl[i], min(len(ref), DS.MAX_TOKENS), a)
            self.assertEqual(c["plan_ids"][i, :pl[i]].tolist(), ref[:DS.MAX_TOKENS], a)
            txt = "\n".join(S["ocr_text"][(a, k)] for k in range(n_img[a]) if S["ocr_text"][(a, k)])   # 有字图按 idx 拼接
            ref = [t for t in tk.encode(txt).ids if t != SY.SPECIAL_ID]
            self.assertEqual(ol[i], min(len(ref), DS.MAX_TOKENS), a)
            self.assertEqual(c["ocr_ids"][i, :ol[i]].tolist(), ref[:DS.MAX_TOKENS], a)
            self.assertTrue((c["plan_ids"][i, pl[i]:] == 0).all() and (c["ocr_ids"][i, ol[i]:] == 0).all(), a)
        self.assertEqual(int((pl == DS.MAX_TOKENS).sum()), 1)               # 那个超长 aweme 被截断到 128
        self.assertEqual(meta["plan"]["n_truncated"], 1)
        self.assertGreater(meta["plan"]["len_max"], DS.MAX_TOKENS)
        self.assertGreaterEqual(meta["plan"]["n_special_removed"], 1)       # special 字面量被丢掉
        self.assertNotIn(SY.SPECIAL_ID, c["plan_ids"])
        self.assertNotIn(SY.SPECIAL_ID, c["ocr_ids"])
        self.assertGreater(int((ol == 0).sum()), 0)                          # 有整篇无字的 aweme（token mask 全 False）
        self.assertEqual(meta["ocr"]["n_nonempty"], int((ol > 0).sum()))
        self.assertEqual((meta["n_awemes"], meta["max_len"]), (len(A), DS.MAX_TOKENS))
        self.assertEqual(meta["plan"]["field"], "plan")                       # 只取 plan 字段，query / prompt 不进文本
        rows = DS.cache_rows_for(c, A[::-1] + ["aw_nothere", ""])
        self.assertEqual(rows.tolist(), list(range(len(A)))[::-1] + [-1, -1])
        self.assertEqual(DS.cache_rows_for(c, []).tolist(), [])

    def test_tokenize_texts_and_text_sources(self):
        tk = SY.FakeTokenizer()
        texts = ["buy sale", "", "<|endoftext|> top", " ".join(["x"] * 40), "old."]
        ids, ln, st = DS.tokenize_texts(tk, texts, max_len=16, special=[SY.SPECIAL_ID])
        exp = [[0, 1], [], [2], [SY.UNK_ID] * 16, [8]]
        self.assertEqual((tuple(ids.shape), ids.dtype, ln.dtype, ln.shape), ((5, 16), np.dtype("int32"), np.dtype("int16"), (5,)))
        for i, e in enumerate(exp):
            self.assertEqual(ids[i, :ln[i]].tolist(), e, i)
            self.assertTrue((ids[i, ln[i]:] == 0).all(), i)
        self.assertEqual(ln.tolist(), [2, 0, 1, 16, 1])
        self.assertEqual((st["n"], st["n_nonempty"], st["n_truncated"], st["n_special_removed"], st["n_tokens"], st["len_max"]),
                         (5, 4, 1, 1, 44, 40))
        self.assertEqual((st["len_p50"], st["len_p90"], st["len_p99"]), (1, 24, 38))   # 全长（截断前）的分位数，线性插值后取整

        class EncOnly:                                                        # 只有 encode 的 tokenizer 也能用
            def encode(self, t, add_special_tokens=False):
                return tk.encode(t)

        ids2, ln2, _ = DS.tokenize_texts(EncOnly(), texts, 16, [SY.SPECIAL_ID])
        self.assertTrue(np.array_equal(ids, ids2) and np.array_equal(ln, ln2))
        self.assertEqual(int(ids[0, 0]), 0)                                   # id 0 是真 token：掩码只能靠 len
        self.assertEqual(DS.tokenize_texts(tk, [], 8)[0].shape, (0, 8))
        # 文本源：plan 只取 plan 字段；OCR 按 idx 升序拼、空行跳过
        self.assertEqual(DS.plan_text_of({"plan": " a ", "query": "q", "prompt": "p"}), "a")
        self.assertEqual(DS.plan_text_of({"prompt": "only prompt"}), "")
        self.assertEqual(DS.read_plan_texts(self.S["plan_dir"], self.S["awemes"][:5], workers=2),
                         {a: self.S["plan_text"][a] for a in self.S["awemes"][:5]})
        self.assertEqual(DS.read_plan_texts(self.S["plan_dir"], ["aw_nothere"], workers=1, min_coverage=0), {"aw_nothere": ""})
        p = os.path.join(self.tmp, "ocr_lines_test.jsonl")
        with open(p, "w", encoding="utf-8") as f:
            f.write('{"aweme": "a1", "idx": 1, "text": " second "}\n\n{"aweme": "a1", "idx": 0, "text": "first"}\n'
                    '{"aweme": "a1", "idx": 2, "text": ""}\n{"aweme": "a2", "text": "no idx"}\n')
        self.assertEqual(DS.read_ocr_texts(p, workers=1), {"a1": "first\nsecond", "a2": "no idx"})
        self.assertEqual(DS.special_token_ids(self.S["qwen_dir"]), [SY.SPECIAL_ID])

    def test_tok_vocab_scratch_train_only(self):
        S, D0 = self.S, self.D0
        c = DS.load_token_cache(S["tokens"])
        A = len(S["awemes"])
        tr_aw = np.zeros(A, bool)
        tr_aw[D0.u_aw[D0.train_units]] = True
        rows_tr = DS.cache_rows_for(c, S["awemes"])[tr_aw]                   # train unit 引用到的 aweme 在缓存里的行
        self.assertGreater(len(rows_tr), 50)
        all_rows = np.arange(A)

        def counts(rows):
            cc = collections.Counter()                                       # 只数长度以内的位置（补的 pad 0 不算）
            for key in ("plan", "ocr"):
                for r in rows:
                    cc.update(c[key + "_ids"][r, :c[key + "_len"][r]].tolist())
            return cc

        cnt = counts(rows_tr)
        self.assertEqual(sorted(cnt), list(range(len(SY.VOCAB))))           # 假 tokenizer：文本里只有这 24 个词
        self.assertGreater(cnt[0], 0)                                        # Qwen id 0 是真 token（"buy"）
        for name, rows in (("全部 train aweme", rows_tr), ("前 5 个 train aweme", rows_tr[:5])):
            c2 = counts(rows)
            for mf in (1, 5):
                remap, nv = DS.build_tok_vocab(c, rows, mf)                 # 词表只由给的 rows（训练集）统计
                keep = sorted(k for k, v in c2.items() if v >= mf)
                self.assertEqual(nv, len(keep), (name, mf))
                self.assertEqual([int(remap[k]) for k in keep], list(range(1, nv + 1)), (name, mf))
                self.assertTrue(all(int(remap[k]) == 0 for k, v in c2.items() if v < mf), (name, mf))      # 低频 → 0
                self.assertTrue(all(int(remap[k]) == 0 for k in range(len(remap)) if k not in c2), (name, mf))
        mx = int(max(c["plan_ids"].max(), c["ocr_ids"].max()))
        remap, nv = DS.build_tok_vocab(c, rows_tr, 5)
        self.assertEqual((len(remap), nv, int(remap[0])), (mx + 2, len(cnt), 1 + sorted(cnt).index(0)))   # id 0 够频繁 → 照常入表
        self.assertEqual(DS.build_tok_vocab(c, np.array([], np.int64), 5)[1], 0)     # 不给 rows → 空词表（表里只剩第 0 行）
        self.assertEqual(DS.build_tok_vocab(c, np.array([], np.int64), 5)[0].tolist(), [0] * (mx + 2))
        # V5Data(text="C")：TokStore 里是紧凑 id；pad 位（靠长度）和未入表的 token 位置被 mask 掉
        D = SY.make_data(S, "both", "C", ocr=True)
        D.to("cpu")
        self.assertEqual((D.tok_vocab, int(D.cfg.tok_vocab)), (nv, nv))
        self.assertTrue(np.array_equal(D.tok_remap, remap))
        self.assertEqual(D.tok_vocab_list, [k for k in range(len(remap)) if remap[k]])   # 入表的 Qwen id（随 ckpt 复核）
        for key, store in (("plan", D.plan_tok), ("ocr", D.ocr_tok)):
            ids, m = store.gather(torch.arange(A))
            raw, ln = c[key + "_ids"][all_rows], c[key + "_len"][all_rows].astype(int)
            inside = np.arange(raw.shape[1])[None, :] < ln[:, None]       # 长度以内 = 真 token；之外是补的 0
            self.assertTrue(np.array_equal(m.numpy(), inside & (remap[raw] != 0)), key)
            self.assertTrue(np.array_equal(ids.numpy(), remap[raw]), key)   # 紧凑 id = remap[Qwen id]
            self.assertTrue(m.numpy()[raw == 0].any(), key)                 # 真 token id 0（"buy"）没有被当成 pad 丢掉
            self.assertEqual((int(ids[m].min()), int(ids[m].max())), (1, nv), key)
        m = D.ocr_tok.gather(torch.arange(A))[1].numpy()
        self.assertGreater(int(m[~tr_aw].sum()), 0)                          # val/test 文本里有入表的词（共用一套 id）
        pm = D.plan_tok.gather(torch.arange(A))[1].numpy()
        self.assertEqual(int(m[tr_aw].sum()) + int(pm[tr_aw].sum()), sum(cnt.values()))   # train 文本里的 token 全部入表（都够频繁）
        self.assertEqual(sum(v for k, v in cnt.items() if v >= 5), sum(cnt.values()))
        self.assertIsNone(D.tok_table)
        self.assertEqual(D.cfg.tok_source, {})                                # 路径 C 不需要 Qwen 权重
        # 低频阈值调大 → 词表变小（min_freq 是 CLI 参数，随 ckpt 复核）
        D9 = SY.make_data(S, "both", "C", tok_min_freq=100000, ocr=True)
        self.assertEqual(D9.tok_vocab, 0)
        self.assertFalse(D9.ocr_tok.mask.any())

    # ---------------------------------------------------------------- safetensors（frozen table）
    def test_safetensors_reader(self):
        S = self.S
        qd = S["qwen_dir"]
        sh1, sh2 = (os.path.join(qd, f"model-0000{k}-of-00004.safetensors") for k in (1, 2))
        n, hdr = DS.st_header(sh2)
        info = hdr[DS.QWEN_EMBED_TENSOR]
        self.assertEqual((info["dtype"], info["shape"]), ("BF16", [SY.V_ROWS, SY.V_DIM]))
        self.assertEqual((8 + n) % 8, 0)                                       # 数据区 8 字节对齐
        shard, nh, inf2 = DS.st_locate(qd, DS.QWEN_EMBED_TENSOR)
        self.assertTrue(shard.endswith("model-00002-of-00004.safetensors") and nh == n and inf2 == info)
        self.assertTrue(DS.st_locate(qd, "dummy.weight")[0].endswith("model-00001-of-00004.safetensors"))
        with self.assertRaises(KeyError):
            DS.st_locate(qd, "nope.weight")
        self.assertTrue(np.array_equal(DS.read_st_tensor(sh2, n, info, workers=3), SY.to_bf16_bits(S["table"])))
        n1, h1 = DS.st_header(sh1)
        self.assertTrue(np.array_equal(DS.read_st_tensor(sh1, n1, h1["dummy.weight"], 1), np.arange(6, dtype=np.float32)))
        self.assertEqual(DS.read_st_tensor(sh1, n1, h1["dummy.weight"], 1).dtype, np.float32)
        with self.assertRaises(IOError):
            DS.read_st_tensor(sh1, n1, dict(h1["dummy.weight"], data_offsets=[0, 100]), 1)
        with self.assertRaises(TypeError):
            DS.read_st_tensor(sh1, n1, dict(h1["dummy.weight"], dtype="F8"), 1)
        t, meta = DS.load_qwen_embed(qd, workers=3)
        self.assertEqual((tuple(t.shape), t.dtype, t.is_contiguous()), ((SY.V_ROWS, SY.V_DIM), torch.bfloat16, True))
        back = t.float().numpy()
        self.assertTrue(np.array_equal(back, SY.bf16_to_f32(SY.to_bf16_bits(S["table"]))))   # 位模式原样读进 bf16
        self.assertLess(float(np.abs(back - S["table"]).max() / np.abs(S["table"]).max()), 0.01)
        self.assertEqual((meta["shape"], meta["n_params_frozen"]), ([SY.V_ROWS, SY.V_DIM], SY.V_ROWS * SY.V_DIM))
        self.assertTrue(meta["shard"].endswith("model-00002-of-00004.safetensors"))
        qd2 = os.path.join(self.tmp, "qwen_noindex")                           # 没有 index.json：逐分片读头找
        shutil.copytree(qd, qd2)
        os.remove(os.path.join(qd2, "model.safetensors.index.json"))
        self.assertTrue(DS.st_locate(qd2, DS.QWEN_EMBED_TENSOR)[0].endswith("model-00002-of-00004.safetensors"))
        with self.assertRaises(KeyError):
            DS.st_locate(qd2, "nope.weight")
        with self.assertRaises(FileNotFoundError):
            DS.load_qwen_embed(os.path.join(self.tmp, "no_such_qwen"))
        self.assertEqual(len(DS.read_bytes(sh2, workers=8)), os.path.getsize(sh2))

    # ---------------------------------------------------------------- pair 表
    def test_load_pairs_and_errors(self):
        S, D0 = self.S, self.D0
        T = D0.pairs["val"]
        s = T.summary()
        self.assertEqual((s["n_pairs"], s["n_inter"] + s["n_cross"], s["n_ctr20"], s["n_ctr20_inter"] + s["n_ctr20_cross"]),
                         (len(T), len(T), int(T.is20.sum()), int(T.is20.sum())))
        self.assertIsNone(D0.pairs["train"].url_a)                             # split.json 给了 train_urls → train 不读 url 列
        self.assertIsNotNone(T.url_a)
        self.assertEqual((T.ptype.dtype, T.y.dtype, T.ua.dtype), (np.int8, np.int8, np.int64))
        self.assertTrue((T.show_a > 0).all() and (T.click_a >= 0).all())
        T2 = DS.load_pairs(T.path, with_urls=False, n_units=len(S["units"]))
        self.assertIsNone(T2.url_a)
        self.assertTrue(np.array_equal(T2.ua, T.ua) and np.array_equal(T2.y, T.y) and np.array_equal(T2.is20, T.is20))
        row = ["inter", 0, 1, "ua", "ub", 5, 5, 20261101, 20261101, "10.0", "12.0", "1.0", "0.0", "1", "1"]
        self.assertEqual(len(DS.load_pairs(self._write_csv("ok.csv", list(DS.PAIR_COLS), [row]), n_units=2)), 1)
        perm = list(reversed(list(DS.PAIR_COLS)))                              # 列顺序打乱 / 多一列也能读（按列名取）
        g2 = self._write_csv("perm.csv", perm, [[row[list(DS.PAIR_COLS).index(c)] for c in perm]])
        T3 = DS.load_pairs(g2, n_units=2)
        self.assertEqual((int(T3.ua[0]), int(T3.ub[0]), float(T3.show_a[0]), bool(T3.is20[0]), int(T3.y[0])),
                         (0, 1, 10.0, True, 1))
        self.assertEqual(len(DS.load_pairs(self._write_csv("extra.csv", list(DS.PAIR_COLS) + ["zz"], [row + ["q"]]),
                                           n_units=2)), 1)
        cases = {"missing col": (list(DS.PAIR_COLS[:-1]), [row[:-1]]),
                 "empty": (list(DS.PAIR_COLS), []),
                 "bad type": (list(DS.PAIR_COLS), [["xx"] + row[1:]]),
                 "ragged": (list(DS.PAIR_COLS), [row + ["x"]]),
                 "ua oob": (list(DS.PAIR_COLS), [row[:1] + [9] + row[2:]]),
                 "y bad": (list(DS.PAIR_COLS), [row[:-1] + ["-1"]])}
        for name, spec in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                DS.load_pairs(self._write_csv("bad.csv", *spec), n_units=2)
        self.assertEqual(DS.split_units(T).tolist(), D0.val_units.tolist())

    # ---------------------------------------------------------------- isq 权重 / 采样 / 步数
    def test_isq_weights(self):
        D0 = self.D0
        T = D0.pairs["train"]
        for alpha in (0.0, 0.5, 1.0):
            for pt in ("both", "inter"):
                idx = D0.ctr20_idx("train", pt)
                w, n = DS.isq_weights(T, idx, alpha)
                self.assertEqual((w.dtype, w.shape), (np.float32, (len(idx),)))
                ca, cb = T.camp_a[idx].tolist(), T.camp_b[idx].tolist()
                cnt = collections.Counter(ca)
                for b, x in zip(cb, (T.ptype[idx] == DS.CROSS).tolist()):
                    if x:
                        cnt[b] += 1
                camps = sorted(cnt)
                self.assertEqual(n.tolist(), [cnt[c] for c in camps], (alpha, pt))
                w1 = {c: cnt[c] ** (-alpha) for c in camps}
                ref = np.array([math.sqrt(w1[a] * w1[b]) for a, b in zip(ca, cb)])   # inter：1/n^α；cross：两侧几何平均
                ref = ref / ref.mean()
                self.assertAlmostEqual(float(w.mean()), 1.0, places=6, msg=(alpha, pt))
                np.testing.assert_allclose(w, ref, rtol=2e-6, err_msg=(alpha, pt))
                if alpha == 0.5:                                                # inter pair = 1/sqrt(n_campaign)，按均值归一
                    ii = [k for k, a, b in zip(range(len(idx)), ca, cb) if a == b]
                    ref_all = np.array([math.sqrt(w1[a] * w1[b]) for a, b in zip(ca, cb)])
                    np.testing.assert_allclose(w[ii], ref_all[ii] / ref_all.mean(), rtol=2e-6)
        idx = D0.ctr20_idx("train")
        w, _ = DS.isq_weights(T, idx, 0.5)
        wi = {c: [] for c in set(T.camp_a[idx].tolist())}
        for k, a, b in zip(range(len(idx)), T.camp_a[idx].tolist(), T.camp_b[idx].tolist()):
            if a == b:
                wi[a].append(float(w[k]))
        cs = sorted(wi, key=lambda c: -len(wi[c]))
        self.assertGreater(len(wi[cs[0]]), len(wi[cs[-1]]))
        self.assertLess(float(np.mean(wi[cs[0]])), float(np.mean(wi[cs[-1]])))   # pair 多的 campaign 权重小

    def test_pair_stream(self):
        D0 = self.D0
        T = D0.pairs["train"]
        tr = D0.ctr20_idx("train")
        pi, pc = tr[T.ptype[tr] == DS.INTER], tr[T.ptype[tr] == DS.CROSS]
        self.assertGreater(len(pi), 16)
        B = 16
        st = DS.PairStream({DS.INTER: pi, DS.CROSS: pc}, B, "both", np.random.default_rng(3))
        nb = max(-(-len(pi) // (B // 2)), -(-len(pc) // (B // 2))) + 1
        got_i, got_c, seen = [], [], collections.Counter()
        for _ in range(nb):
            x = st.next()
            self.assertEqual((len(x), x.dtype), (B, np.int64))
            m = T.ptype[x] == DS.INTER
            self.assertEqual(int(m.sum()), B // 2)                       # inter : cross = 1:1
            got_i += x[m].tolist()
            got_c += x[~m].tolist()
            seen.update(x.tolist())
        self.assertEqual(len(set(got_i[:(len(pi) // (B // 2)) * (B // 2)])), (len(pi) // (B // 2)) * (B // 2))   # epoch 内无放回
        self.assertEqual(len(set(got_c[:(len(pc) // (B // 2)) * (B // 2)])), (len(pc) // (B // 2)) * (B // 2))
        self.assertEqual(set(seen), set(tr.tolist()))                     # 一个 epoch 多一点：每条都见过
        self.assertGreater(len(got_i), len(pi))
        self.assertGreater(len(got_c), len(pc))
        self.assertTrue(set(got_i) <= set(pi.tolist()) and set(got_c) <= set(pc.tolist()))
        st5 = DS.PairStream({DS.INTER: pi, DS.CROSS: pc}, 5, "both", np.random.default_rng(0))   # 奇数 batch：inter 多 1 条
        for _ in range(30):
            x = st5.next()
            self.assertEqual((len(x), int((T.ptype[x] == DS.INTER).sum())), (5, 3))
        st_i = DS.PairStream({DS.INTER: pi, DS.CROSS: pc}, 7, "inter", np.random.default_rng(0))
        seen_i = []
        for _ in range(-(-len(pi) // 7)):
            x = st_i.next()
            self.assertEqual((len(x), int((T.ptype[x] == DS.INTER).sum())), (7, 7))
            seen_i += x.tolist()
        self.assertEqual(len(set(seen_i)), len(pi))
        for pools, pt in (({DS.INTER: pi}, "both"), ({DS.CROSS: pc}, "both"), ({}, "inter"), ({DS.INTER: np.array([], np.int64)}, "inter")):
            with self.subTest(pt=pt, n_pools=len(pools)), self.assertRaises(ValueError):
                DS.PairStream(pools, 4, pt).next()

    def test_plan_steps(self):
        D0 = self.D0
        T = D0.pairs["train"]
        tr = D0.ctr20_idx("train")
        ni, nb = int((T.ptype[tr] == DS.INTER).sum()), len(tr)
        self.assertEqual(DS.plan_steps(T, tr, "both", 128, 2.0), math.ceil(2.0 * nb / 128))
        self.assertEqual(DS.plan_steps(T, tr, "inter", 128, 2.0), math.ceil(2.0 * ni / 128))
        self.assertEqual(DS.plan_steps(T, np.arange(len(T)), "both", 128, 2.0), math.ceil(2.0 * nb / 128))   # 给全部 pair 也只数 ctr20
        self.assertEqual(DS.plan_steps(T, tr, "both", 100000, 0.5), 1)
        for pt in ("both", "inter"):
            with self.assertRaises(ValueError):
                DS.plan_steps(T, np.flatnonzero(~T.is20), pt, 128, 2.0)
        with self.assertRaises(ValueError):
            DS.plan_steps(T, np.array([], np.int64), "both", 128, 2.0)

    # ---------------------------------------------------------------- AUC / 指标
    def test_pair_auc_bruteforce(self):
        rng = np.random.default_rng(1)
        n_cmp = 0
        for _ in range(40):
            k = int(rng.integers(4, 300))
            y = rng.random(k) < float(rng.uniform(0.2, 0.8))
            d = rng.integers(-3, 4, k).astype(float) if rng.random() < 0.7 else rng.normal(size=k)   # 大量 ties
            if y.all() or not y.any():
                continue
            self.assertAlmostEqual(DS.pair_auc(y, d), brute_auc(y, d), places=12)
            n_cmp += 1
        self.assertGreater(n_cmp, 25)
        self.assertEqual(DS.pair_auc([1, 1, 0], [2.0, 1.0, -1.0]), 1.0)      # y=1 表示 a 应该更高
        self.assertEqual(DS.pair_auc([1, 0], [1.0, 1.0]), 0.5)                # ties 记 0.5
        self.assertEqual(DS.pair_auc([1, 0, 1, 0], [1.0, 1.0, 0.0, 0.0]), 0.5)  # 分数只有两档、每档正负各一
        self.assertEqual(DS.pair_auc([1, 0, 0, 1], [3.0, 3.0, 1.0, 0.0]), 0.375)  # (0.5 + 1 + 0 + 0) / 4：有一对同分
        for y, d in (([1], [1.0]), ([0], [1.0]), ([], []), ([1, 1], [0.5, 0.3])):
            self.assertTrue(math.isnan(DS.pair_auc(y, d)), (y, d))            # 单类 / 空 → NaN（不当 0、不抛）

    def test_metric_aucs_masks(self):
        D0 = self.D0
        rng = np.random.default_rng(5)
        n = D0.units.n
        for w in DS.SPLITS:
            T = D0.pairs[w]
            idx = D0.ctr20_idx(w, "both")
            u = getattr(D0, w + "_units")
            sc = np.full(n, np.nan)
            sc[u] = rng.normal(size=len(u)).astype(np.float32)
            r = DS.metric_aucs(T, idx, sc, D0.train_urls if w != "train" else None)
            is20, inter, y = T.is20[idx], T.ptype[idx] == DS.INTER, T.y[idx] == 1
            d = sc[T.ua[idx]].astype(np.float64) - sc[T.ub[idx]].astype(np.float64)   # float32 分数先升 float64 再相减
            self.assertEqual((r["n_pairs"], r["n_ctr20"], r["n_ctr20_inter"], r["n_ctr20_cross"]),
                             (len(idx), int(is20.sum()), int((is20 & inter).sum()), int((is20 & ~inter).sum())))
            for k, m in (("inter_auc", is20 & inter), ("cross_auc", is20 & ~inter), ("overall_auc", is20)):
                self.assertAlmostEqual(r[k], brute_auc(y[m], d[m]), places=12, msg=(w, k))
            if w == "train":
                self.assertFalse([k for k in r if k.startswith("iso")])
                continue
            same = T.url_a[idx] == T.url_b[idx]
            sa, sb = seen_mask(T.url_a[idx], D0.train_urls), seen_mask(T.url_b[idx], D0.train_urls)
            mi, mc = is20 & inter & same & ~sa, is20 & ~inter & ~same & ~sa & ~sb
            self.assertEqual((r["n_iso_inter"], r["n_iso_cross"]), (int(mi.sum()), int(mc.sum())))
            self.assertAlmostEqual(r["iso_inter_auc"], brute_auc(y[mi], d[mi]), places=12, msg=w)
            self.assertAlmostEqual(r["iso_cross_auc"], brute_auc(y[mc], d[mc]), places=12, msg=w)
            self.assertFalse(sb[mc].any())                                 # iso：两侧 url 都不在 train_urls 里
        T, idx = D0.pairs["val"], D0.ctr20_idx("val")
        sc = np.full(n, 0.5)                                               # 覆盖不全 → 报错而不是悄悄算个偏的 AUC
        sc[T.ua[idx[0]]] = np.nan
        with self.assertRaises(AssertionError):
            DS.metric_aucs(T, idx, sc, D0.train_urls)
        sc = np.full(n, np.nan)
        sc[T.ub[idx]] = 0.5                                                 # 故意留 a 侧全部没分数
        with self.assertRaises(AssertionError):
            DS.metric_aucs(T, idx, sc, D0.train_urls)
        sc = np.full(n, 0.5)
        r = DS.metric_aucs(T, np.arange(len(T)), sc, D0.train_urls)       # 只评 ctr20：非 ctr20 pair 的 unit 没分数也没关系
        sc[np.setdiff1d(np.arange(n), np.unique(np.concatenate([T.ua[T.is20], T.ub[T.is20]])))] = np.nan
        self.assertEqual(DS.metric_aucs(T, np.arange(len(T)), sc, D0.train_urls), r)
        self.assertTrue(all(r[k] == 0.5 for k in r if k.endswith("_auc")))

    # ---------------------------------------------------------------- scores 落盘
    def test_save_and_load_scores(self):
        p = os.path.join(self.tmp, "sc", "scores_val.npz")
        self.assertEqual(DS.save_scores(p, [5, 1, 3, 9], [0.5, -1.25, 2.0, 7.0], note="x"), p)
        with np.load(p, allow_pickle=False) as z:
            self.assertEqual(sorted(z.files), ["note", "score", "unit"])
            self.assertEqual((z["unit"].tolist(), z["unit"].dtype), ([1, 3, 5, 9], np.dtype("int64")))
            self.assertEqual((z["score"].dtype, str(z["note"])), (np.dtype("float32"), "x"))
        u, s = DS.load_scores(p)
        self.assertEqual((u.tolist(), s.tolist()), ([1, 3, 5, 9], [-1.25, 2.0, 0.5, 7.0]))
        self.assertFalse(os.path.exists(p + ".tmp.npz"))
        bad = os.path.join(self.tmp, "sc", "bad.npz")
        for name, (uu, ss) in {"dup": ([1, 1], [0.0, 1.0]), "len": ([1, 2], [0.0]), "empty": ([], []),
                               "nan": ([1, 2], [0.0, float("nan")]), "inf": ([1], [float("inf")])}.items():
            with self.subTest(name), self.assertRaises(ValueError):
                DS.save_scores(bad, uu, ss)
        self.assertFalse(os.path.exists(bad))

    def test_harness_agreement(self):
        S, D0 = self.S, self.D0
        rng = np.random.default_rng(7)
        n = D0.units.n
        out = os.path.join(self.tmp, "harness")
        files, mine = {}, {}
        for w in DS.SPLITS:
            u = getattr(D0, w + "_units")
            files[w] = os.path.join(out, f"scores_{w}.npz")
            DS.save_scores(files[w], u, rng.normal(size=len(u)))
            _, s = DS.load_scores(files[w])
            sc = np.full(n, np.nan)
            sc[u] = s
            mine[w] = DS.metric_aucs(D0.pairs[w], np.arange(len(D0.pairs[w])), sc, None if w == "train" else D0.train_urls)
        res = H.evaluate(S["split_dir"], [files["val"], files["test"]], B=50, seed=0, cluster="two_way", quiet=True)
        self.assertEqual(res["meta"]["seeds"], [0])                         # 目录不叫 seed<k> → 0
        for w in ("val", "test"):
            for m in H.METRICS[w]:
                v = res["metrics"][w][m]
                self.assertAlmostEqual(v["point"], mine[w][m], places=12, msg=f"{w}/{m}")
                self.assertEqual(v["n_pairs"], mine[w][COUNT_KEY[m]], msg=f"{w}/{m}")
                self.assertIsNotNone(v["ci95"])
                self.assertLessEqual(v["ci95"][0], v["point"])
                self.assertGreaterEqual(v["ci95"][1], v["point"])
        self.assertTrue(all(res["metrics"]["train"][m]["point"] is None and "skipped" in res["metrics"]["train"][m]
                            for m in H.METRICS["train"]))                  # 没给 train 分数 → 跳过，不报错
        res = H.evaluate(S["split_dir"], list(files.values()), B=0, quiet=True)   # 给了 train 分数 → in-sample train 也算
        for m in H.METRICS["train"]:
            self.assertAlmostEqual(res["metrics"]["train"][m]["point"], mine["train"][m], places=12, msg=m)
        self.assertIsNone(res["metrics"]["val"]["inter_auc"]["ci95"])       # B=0：只给点估计
        md = os.path.join(out, "report.md")
        H.write_report(md, res["metrics"], res["meta"], {w: list(res["metrics"][w]) for w in res["metrics"]})
        self.assertIn("| iso_inter_auc |", _read(md))
        # seed 目录名 → harness 识别 seed；点估计 = 逐 seed 均值
        for seed, val in ((42, 0.0), (43, 1.0)):
            for w in ("val", "test"):
                uw = getattr(D0, w + "_units")
                DS.save_scores(os.path.join(out, "h2", f"seed{seed}", f"scores_{w}.npz"), uw, np.full(len(uw), val))
        fl = [os.path.join(out, "h2", f"seed{s}", f"scores_{w}.npz") for s in (42, 43) for w in ("val", "test")]
        self.assertEqual([H.seed_of(f) for f in fl], [42, 42, 43, 43])
        r = H.evaluate(S["split_dir"], fl, B=10, quiet=True)
        v = r["metrics"]["val"]["inter_auc"]
        self.assertEqual((v["n_seeds"], sorted(v["per_seed"])), (2, ["42", "43"]))
        self.assertEqual((v["per_seed"]["42"]["point"], v["per_seed"]["43"]["point"], v["point"]), (0.5, 0.5, 0.5))  # 全同分 ties=0.5
        self.assertEqual(r["metrics"]["test"]["inter_auc"]["point"], 0.5)

    # ---------------------------------------------------------------- 序列特征
    def test_seq_store_and_title_matrix(self):
        S = self.S
        d = DS.load_npz_dict(feat_path(S, "ocr_emb_l14.npz"), 1)
        st, dim, info = DS.build_seq_store(d, S["awemes"], DS.MAX_IMAGES)
        self.assertEqual((dim, st.X.dtype, st.max_n), (SY.DIMS["ocr"], np.float16, DS.MAX_IMAGES))
        self.assertEqual(info["n_zero_rows_dropped"], sum(int((v == 0).all(1).sum()) for v in d.values()))
        self.assertEqual(int(st.n_slot.sum()), sum(min(len(v), 8) for v in d.values()))
        st.to("cpu")
        for a in (S["awemes"][0], S["awemes"][len(S["awemes"]) // 2], S["awemes"][-1]):
            i = S["awemes"].index(a)
            x, m = st.gather(torch.tensor([i]))
            self.assertEqual((tuple(x.shape), tuple(m.shape), x.dtype), ((1, DS.MAX_IMAGES, dim), (1, DS.MAX_IMAGES), torch.float32))
            ref = np.asarray(d[a], np.float32)[:8]
            self.assertEqual(int(st.n_slot[i]), len(ref))
            ref = ref[~(ref == 0).all(1)]
            self.assertEqual(int(m.sum()), len(ref))
            self.assertTrue(np.array_equal(x[0].numpy()[:len(ref)], ref))      # 原值、保序
            self.assertTrue((x[0].numpy()[len(ref):] == 0).all() and not m[0, len(ref):].any())
        st2, _, info2 = DS.build_seq_store({"a": np.ones((2, 3), np.float16), "b": np.zeros((1, 3), np.float16)}, ["a", "b", "zz"], 8)
        st2.to("cpu")
        x, m = st2.gather(torch.tensor([1, 2]))
        self.assertEqual((int(m.sum()), float(np.abs(x.numpy()).sum()), int(info2["n_zero_rows_dropped"])), (0, 0.0, 1))
        st3, _, info3 = DS.build_seq_store({"a": np.ones((11, 3), np.float16)}, ["a"], 8)
        self.assertEqual((info3["n_awemes_truncated"], int(st3.ln[0]), int(st3.n_slot[0])), (1, 8, 8))
        st4, _, _ = DS.build_seq_store({"a": np.array([[1, 1, 1], [0, 0, 0], [2, 2, 2]], np.float16)}, ["a"], 8)
        self.assertEqual((int(st4.ln[0]), int(st4.n_slot[0])), (2, 3))          # 零行丢掉，但槽数（n_img 用）仍按原始张数
        for bad in ({"a": np.ones((2, 3)) + 0, "b": np.ones((2, 4))}, {"a": np.ones((2, 3)) * np.nan},
                    {"a": np.ones(3)}):
            with self.assertRaises(ValueError):
                DS.build_seq_store(bad, sorted(bad), 8)
        X, tdim, tinfo = DS.build_title_matrix(DS.load_npz_dict(feat_path(S, "text_emb_l14.npz"), 1), self.D0.units.titles)
        txt = DS.load_npz_dict(feat_path(S, "text_emb_l14.npz"), 1)
        self.assertEqual((X.shape, X.dtype, tdim), ((len(S["units"]), SY.DIMS["title"]), np.float16, SY.DIMS["title"]))
        n_fb = sum(u["title"] == "" for u in S["units"])
        self.assertGreater(n_fb, 3)
        for i, u in enumerate(S["units"]):                                  # 空 title 在 unit 表里已经换成 [FEED]
            self.assertTrue(np.array_equal(X[i], np.asarray(txt[u["title"] or DS.FEED_TITLE], np.float16)), i)
        self.assertEqual((tinfo["n_fallback_feed"], tinfo["n_units"]), (0, len(S["units"])))
        X2, _, t2 = DS.build_title_matrix(txt, ["no such title", "title 0", "nope"])     # 查不到 → [FEED] 向量
        self.assertTrue(np.array_equal(X2[0], X2[2]) and np.array_equal(X2[0], np.asarray(txt[DS.FEED_TITLE], np.float16)))
        self.assertTrue(np.array_equal(X2[1], np.asarray(txt["title 0"], np.float16)))
        self.assertEqual((t2["n_fallback_feed"], X2.dtype, X2.shape[1]), (2, np.float16, SY.DIMS["title"]))
        self.assertTrue(np.array_equal(D0_title(self.D0), X))                 # V5Data 装的就是这张表
        with self.assertRaises(KeyError):
            DS.build_title_matrix({"t": np.ones(3)}, ["t"])

    # ---------------------------------------------------------------- 开关
    def test_switch_properties(self):
        D0 = self.D0
        for inputs in DS.INPUTS:
            img, plan, both = inputs in ("img", "both"), inputs in ("plan", "both"), inputs == "both"
            for text, (sent, tok, scratch) in EXP_TEXT.items():
                for ocr in (False, True):
                    cfg = D0.config(inputs, text, ocr=ocr)
                    use_ocr = both and ocr
                    want = {"use_vision": img, "use_plan": plan, "use_ocr": use_ocr, "use_sent": sent, "use_tokens": tok,
                            "tok_scratch": scratch, "use_title": img and sent, "use_num": img}
                    for k, v in want.items():
                        self.assertEqual(getattr(cfg, k), v, f"{inputs}/{text}/{ocr}/{k}")
                    self.assertEqual(DS.V5Config.from_dict(json.loads(json.dumps(cfg.to_dict()))), cfg)   # config 可复原
                    self.assertIsInstance(cfg.to_dict()["id_fields"], list)
                    need = {"vision": img, "title": img and sent, "plan_sent": plan and sent, "ocr_sent": use_ocr and sent,
                            "plan_tok": plan and tok, "ocr_tok": use_ocr and tok}
                    self.assertEqual(SY.make_data(self.S, inputs, text, features=False, ocr=ocr).need, need, f"{inputs}/{text}/{ocr}")
                    self.assertEqual(len(SY.make_data(self.S, inputs, text, features=False, ocr=ocr).need), len(need))
        self.assertEqual([DS.norm_text(x) for x in ("A+B", "ab", " a+b ", "A", "b", "C+B", "cb", "c")],
                         ["A+B", "A+B", "A+B", "A", "B", "C+B", "C+B", "C"])
        self.assertEqual([DS.norm_inputs(x) for x in ("img", " IMG ", "Plan", "both")], ["img", "img", "plan", "both"])
        for bad in ("", "D", "AC", "A+C", "BA"):
            with self.assertRaises(ValueError):
                DS.norm_text(bad)
        for bad in ("", "imgs", "all"):
            with self.assertRaises(ValueError):
                DS.norm_inputs(bad)
        with self.assertRaises(ValueError):                                   # 没有 train 就没有词表
            DS.V5Data(data_dir=self.S["data_dir"], split_dir=self.S["split_dir"], splits=("val", "test"), features=False)

    # ---------------------------------------------------------------- 特征接线
    def test_v5data_feature_wiring(self):
        S = self.S
        U = S["units"]
        vis, pla, ocr, txt = (DS.load_npz_dict(feat_path(S, n), 1) for n in
                              ("vision_emb_l14.npz", "plan_emb_E0_en.npz", "ocr_emb_l14.npz", "text_emb_l14.npz"))
        D = SY.make_data(S, "both", "A+B", ocr=True)
        self.assertIsNone(D.dev)
        self.assertIs(D.to("cpu"), D)
        self.assertEqual(str(D.dev), "cpu")
        A = len(S["awemes"])
        self.assertTrue(all(D.need.values()))
        self.assertEqual((D.cfg.vision_dim, D.cfg.plan_dim, D.cfg.ocr_dim, D.cfg.title_dim, D.cfg.tok_in_dim), (16, 8, 12, 10, 32))
        self.assertEqual((D.cfg.tok_vocab, D.tok_remap), (0, None))
        self.assertEqual((D.tok_source["shape"], D.cfg.tok_source["shape"]), ([SY.V_ROWS, SY.V_DIM], [SY.V_ROWS, SY.V_DIM]))
        self.assertEqual(D.tok_source["dtype"], "BF16")
        self.assertEqual((tuple(D.tok_table.shape), D.tok_table.dtype, D.tok_table.requires_grad),
                         ((SY.V_ROWS, SY.V_DIM), torch.bfloat16, False))
        c = DS.load_token_cache(S["tokens"])
        rows = DS.cache_rows_for(c, S["awemes"])
        self.assertTrue((rows >= 0).all())
        pick = [0, len(U) // 3, len(U) // 2, len(U) - 1]
        b = D.unit_batch(torch.tensor(pick))
        self.assertEqual(sorted(b), sorted(["ids", "n_img", "title", "vision", "vision_mask", "plan_sent", "plan_sent_mask",
                                            "ocr_sent", "ocr_sent_mask", "plan_tok", "plan_tok_mask", "ocr_tok", "ocr_tok_mask"]))
        jc = D.id_fields.index("campaign_id")
        for j, u in enumerate(pick):
            aw, r = U[u]["aweme"], rows[S["awemes"].index(U[u]["aweme"])]
            self.assertEqual(int(b["ids"][j, jc]), int(D.id_ix[u, jc]))
            v = np.asarray(vis[aw], np.float32)[:DS.MAX_IMAGES]             # 图像：前 max_n 张原值 + mask
            self.assertEqual((int(b["vision_mask"][j].sum()), b["vision_mask"][j].dtype), (len(v), torch.bool))
            self.assertTrue(np.array_equal(b["vision"][j].numpy()[:len(v)], v))
            self.assertAlmostEqual(float(b["n_img"][j, 0]), min(len(vis[aw]), DS.MAX_IMAGES) / float(DS.MAX_IMAGES))
            self.assertTrue(np.array_equal(b["title"][j].numpy(), np.asarray(txt[U[u]["title"] or DS.FEED_TITLE], np.float32)))
            for key in ("plan", "ocr"):                                     # 句子级：零行（无字图）丢掉
                p = np.asarray((pla if key == "plan" else ocr)[aw], np.float32)[:DS.MAX_IMAGES]
                p = p[~(p == 0).all(1)]
                self.assertTrue(np.array_equal(b[key + "_sent"][j].numpy()[:len(p)], p), (j, key))
                self.assertEqual(int(b[key + "_sent_mask"][j].sum()), len(p))
                self.assertTrue(not b[key + "_sent_mask"][j, len(p):].any())
                L = int(c[key + "_len"][r])                                  # token 级：plan 用 plan 文本、OCR 用 OCR 文本
                self.assertTrue(torch.equal(b[key + "_tok"][j], torch.from_numpy(c[key + "_ids"][r].astype(np.int64))))
                self.assertEqual(int(b[key + "_tok_mask"][j].sum()), L)
                self.assertTrue(bool(b[key + "_tok_mask"][j, :L].all()) and not b[key + "_tok_mask"][j, L:].any())
        has = [i for i in range(A) if c["ocr_len"][i] > 0]
        self.assertGreater(len(has), A // 2)
        k = has[len(has) // 2]
        self.assertFalse(np.array_equal(c["plan_ids"][k], c["ocr_ids"][k]))   # OCR 分支吃的不是 plan 文本
        empty = [i for i in range(A) if c["ocr_len"][i] == 0]
        self.assertTrue(empty and c["ocr_ids"][empty[0]].sum() == 0)
        # max_n / max_tokens 可调
        D2 = SY.make_data(S, "img", "B", max_n=2).to("cpu")
        b2 = D2.unit_batch(torch.tensor(pick))
        self.assertEqual((tuple(b2["vision"].shape), int(b2["vision_mask"].sum())),
                         ((4, 2, 16), sum(min(len(vis[U[u]["aweme"]]), 2) for u in pick)))

    # ---------------------------------------------------------------- P1-5 / P1-6（review 修复）
    def test_struct_auto_width_resolves_from_npz(self):
        """`--vision-encoder auto` + `features=False`（struct 出表）：宽度从 npz header 解析，不许静默按 768。"""
        S, nope = self.S, os.path.join(self.tmp, "no_such_vision.npz")
        D = SY.make_data(S, "img", "B", features=False)                     # auto + 合成 16 维 npz
        self.assertEqual((D.vision_encoder, D.cfg_vision_dim), ("auto", 16))
        self.assertEqual(D.config().vision_dim, 16)
        self.assertIsNone(D.vision)                                          # features=False：没装数组
        with self.assertRaisesRegex(ValueError, "无法从 .* 解析视觉宽度"):      # 文件不可读 → 明确报错
            SY.make_data(S, "img", "B", features=False, paths={"vision": nope})
        # 显式给底座时用常量宽度、不读文件（struct 不装载特征的前提）
        D2 = SY.make_data(S, "img", "B", features=False, paths={"vision": nope}, vision_encoder="clipL14")
        self.assertEqual(D2.cfg_vision_dim, 768)                             # 显式底座 → 常量（不读文件）
        D3 = SY.make_data(S, "plan", "B", features=False)                    # plan 臂不用视觉：占位宽度，不读文件
        self.assertEqual((D3.inputs, D3.cfg_vision_dim), ("plan", 1152))
        # CLI 上 struct 必须能指到自定义 npz（P1-5 的另一半）
        from code.reward.ctr.train import train_ctr_rm_v5 as TV
        a = TV.build_parser().parse_args(["struct", "--vision-encoder", "auto", "--vision-npz", "/tmp/x.npz"])
        self.assertEqual((a.cmd, a.vision_encoder, a.vision_npz), ("struct", "auto", "/tmp/x.npz"))
        self.assertEqual(TV.feature_paths(a)["vision"], "/tmp/x.npz")

    def test_vision_l2_norm_stats_warns_on_scale_change(self):
        """`--vision-npz` 换了尺度（非单位范数）时要告警并给出前 3 行，不许静默训练（P1-6）。"""
        unit = np.full((20, 4), 0.5, np.float16)                             # ‖v‖ = 1
        st = DS._l2_norm_stats(unit)
        self.assertEqual((st["n_outside_tol"], round(st["mean"], 5)), (0, 1.0))
        logs = []
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            st2 = DS._l2_norm_stats(unit * 4.0, log=logs.append)             # ‖v‖ = 4
        self.assertEqual(st2["n_outside_tol"], 20)
        self.assertEqual(st2["tol"], 0.01)
        self.assertTrue(any(issubclass(x.category, RuntimeWarning) for x in w), [str(x.message) for x in w])
        self.assertTrue(any("L2 范数偏离 1" in str(x.message) and "前 3 行" in str(x.message) for x in w))
        self.assertEqual(len(logs), 1)
        self.assertIn("row=[0, 1, 2]", logs[0])                              # 抽样步长 1 → 原始行号就是 0/1/2
        self.assertIn("4.0", logs[0])
        # 真 V5Data 装载时把 stats 写下来（回归：字段名 / 结构不变）
        D = SY.make_data(self.S, "img", "B", vision_encoder="auto", vision_mode="pool")
        self.assertIn("l2_norm", D.stats["vision"])
        self.assertIn("n_outside_tol", D.stats["vision"]["l2_norm"])

    def test_text_paths_dependency(self):
        S = self.S
        nope = os.path.join(self.tmp, "no_such_file.npz")
        no_qwen = os.path.join(self.tmp, "no_qwen")
        D = SY.make_data(S, "both", "B", paths={"tokens": nope}, qwen_dir=no_qwen, ocr=True)     # B：不需要 token 缓存，也不需要 Qwen 权重
        D.to("cpu")
        self.assertEqual((D.tok_table, D.plan_tok, D.ocr_tok, D.cfg.tok_source), (None, None, None, {}))
        self.assertIsNotNone(D.plan_sent)
        self.assertEqual(sorted(D.unit_batch(torch.tensor([0, 1]))),
                         sorted(["ids", "n_img", "title", "vision", "vision_mask", "plan_sent", "plan_sent_mask",
                                 "ocr_sent", "ocr_sent_mask"]))
        D = SY.make_data(S, "both", "C", qwen_dir=no_qwen, ocr=True)                            # C：要 token 缓存（词表从它统计），不要 Qwen 权重
        D.to("cpu")
        self.assertEqual((D.tok_table, D.tok_vocab > 0, D.tok_remap is not None), (None, True, True))
        with self.assertRaisesRegex(FileNotFoundError, "路径 A"):                     # A：缺权重 → 明确报错（→ 降级 B）
            SY.make_data(S, "both", "A", qwen_dir=no_qwen, ocr=True)
        with self.assertRaises(FileNotFoundError):
            SY.make_data(S, "both", "A+B", paths={"tokens": nope}, ocr=True)
        with self.assertRaises(FileNotFoundError):
            SY.make_data(S, "both", "B", paths={"ocr": nope}, ocr=True)
        D = SY.make_data(S, "img", "A+B", paths={"tokens": nope, "plan": nope, "ocr": nope})   # img 臂：不读 plan / OCR / token
        D.to("cpu")
        self.assertEqual(sorted(k for k, v in D.need.items() if v), ["title", "vision"])
        self.assertEqual((D.plan_sent, D.ocr_sent, D.plan_tok, D.ocr_tok, D.tok_table), (None,) * 5)
        self.assertEqual(sorted(D.unit_batch(torch.tensor([0]))), ["ids", "n_img", "title", "vision", "vision_mask"])
        self.assertFalse(D.cfg.use_plan or D.cfg.use_ocr)                    # 没有 plan/OCR 分支可挂 token（use_tokens 是文本级开关）
        D = SY.make_data(S, "plan", "B", paths={"vision": nope, "ocr": nope, "title": nope, "tokens": nope})   # plan 臂：不读图像 / OCR / title
        D.to("cpu")
        self.assertEqual(sorted(k for k, v in D.need.items() if v), ["plan_sent"])
        self.assertEqual(sorted(D.unit_batch(torch.tensor([0]))), ["ids", "plan_sent", "plan_sent_mask"])
        self.assertFalse(D.cfg.use_vision or D.cfg.use_title or D.cfg.use_num or D.cfg.use_ocr)

    # ---------------------------------------------------------------- F5 / OCR 回归测试
    def test_f5_read_plan_texts_failures(self):
        """F5: plan 目录不存在、无 JSON、JSON 损坏 / 覆盖率 < 90% 时 read_plan_texts 与 build_token_cache 直接失败；非预期异常不吞。"""
        S = self.S
        aws = S["awemes"][:10]
        with self.assertRaises(FileNotFoundError):
            DS.read_plan_texts(os.path.join(self.tmp, "no_such_plan_dir"), aws, workers=1)
        empty_dir = os.path.join(self.tmp, "empty_plan_dir")
        os.makedirs(empty_dir, exist_ok=True)
        with self.assertRaises(FileNotFoundError):
            DS.read_plan_texts(empty_dir, aws, workers=1)
        bad_dir = os.path.join(self.tmp, "bad_plan_dir")
        os.makedirs(bad_dir, exist_ok=True)
        for i, a in enumerate(aws):
            with open(os.path.join(bad_dir, a + ".json"), "w", encoding="utf-8") as f:
                if i < 8:
                    f.write("{broken json")                                    # 8/10 坏掉 → 覆盖率 20% < 90%
                else:
                    json.dump({"plan": "good plan"}, f)
        with self.assertRaisesRegex(ValueError, "覆盖率过低"):
            DS.read_plan_texts(bad_dir, aws, workers=1)
        with self.assertRaisesRegex(ValueError, "覆盖率过低"):
            DS.build_token_cache(os.path.join(self.tmp, "bad_tok.npz"), aws, bad_dir, S["ocr_lines"],
                                 model_dir=S["qwen_dir"], workers=1, tok=SY.FakeTokenizer())
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "bad_tok.npz")))
        # 非预期异常（非 OSError/ValueError）不能被吞成空文本
        with unittest.mock.patch("code.reward.ctr.data.dataset_v5.json.load", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                DS.read_plan_texts(bad_dir, aws[:1], workers=1)

    def test_ocr_default_off_in_v5data(self):
        """默认 ocr=False 时 both 臂只开 img+plan（不读 OCR 特征、不建 OCR 分支）；ocr=True 才开启。"""
        S = self.S
        nope = os.path.join(self.tmp, "no_ocr_file.npz")
        D_off = SY.make_data(S, "both", "A+B", paths={"ocr": nope})
        self.assertFalse(D_off.cfg.use_ocr)
        self.assertEqual((D_off.ocr_sent, D_off.ocr_tok), (None, None))
        self.assertEqual(sorted(k for k, v in D_off.need.items() if v), ["plan_sent", "plan_tok", "title", "vision"])
        D_on = SY.make_data(S, "both", "A+B", ocr=True)
        self.assertTrue(D_on.cfg.use_ocr)
        self.assertIsNotNone(D_on.ocr_sent)
        self.assertIsNotNone(D_on.ocr_tok)

    # ---------------------------------------------------------------- Round 2 回归测试 (B, C, D)
    def _write_mini_split(self, name, val_rows, test_rows, train_urls=("https://seen.example/a",)):
        sd = os.path.join(self.tmp, name)
        os.makedirs(sd, exist_ok=True)
        header = list(H.COLS)
        tr_rows = [["inter", 0, 1, train_urls[0], train_urls[0], "c0", "c0", "20261001", "20261001", "1", "1"],
                   ["inter", 1, 0, train_urls[0], train_urls[0], "c0", "c0", "20261001", "20261001", "1", "0"]]
        for fn, rows in (("train_pairs.csv", tr_rows), ("val_pairs.csv", val_rows), ("test_pairs.csv", test_rows)):
            with open(os.path.join(sd, fn), "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(rows)
        with open(os.path.join(sd, "split.json"), "w", encoding="utf-8") as f:
            json.dump({"train_urls": list(train_urls),
                       "files": {"train": "train_pairs.csv", "val": "val_pairs.csv", "test": "test_pairs.csv"}}, f)
        return sd

    def test_b_window_coverage_precheck(self):
        """B: val/test 窗口级覆盖预检——单类+缺分、非 ctr20 缺分均报错；分数齐全的空子集仍返回 None。"""
        base_test = [
            ["inter", 10, 11, "https://seen.example/a", "https://seen.example/a", "c1", "c1", "20261101", "20261101", "1", "1"],
            ["inter", 11, 10, "https://seen.example/a", "https://seen.example/a", "c1", "c1", "20261101", "20261101", "1", "0"],
        ]
        # (a) val 的 inter_auc 全为正例，且 unit 21 缺分 -> 必须抛 AssertionError
        val_all_pos = [
            ["inter", 20, 21, "https://seen.example/a", "https://seen.example/a", "c2", "c2", "20261015", "20261015", "1", "1"],
        ]
        sd_a = self._write_mini_split("b_case_a", val_all_pos, base_test)
        p_val_a = os.path.join(sd_a, "scores_val.npz")
        p_test_a = os.path.join(sd_a, "scores_test.npz")
        np.savez(p_val_a, unit=np.array([20], np.int64), score=np.array([0.5], np.float32))
        np.savez(p_test_a, unit=np.array([10, 11], np.int64), score=np.array([0.5, 0.1], np.float32))
        with self.assertRaisesRegex(AssertionError, r"窗口 val.*seed 0: 1/2"):
            H.evaluate(sd_a, [p_val_a, p_test_a], B=0, quiet=True)

        # (b) 缺分 unit 22 只出现在非 ctr20 pair 里 -> 必须抛 AssertionError
        val_non_ctr20 = [
            ["inter", 20, 21, "https://seen.example/a", "https://seen.example/a", "c2", "c2", "20261015", "20261015", "1", "1"],
            ["inter", 21, 20, "https://seen.example/a", "https://seen.example/a", "c2", "c2", "20261015", "20261015", "1", "0"],
            ["inter", 20, 22, "https://seen.example/a", "https://seen.example/a", "c2", "c2", "20261015", "20261015", "0", "0"],
        ]
        sd_b = self._write_mini_split("b_case_b", val_non_ctr20, base_test)
        p_val_b = os.path.join(sd_b, "scores_val.npz")
        p_test_b = os.path.join(sd_b, "scores_test.npz")
        np.savez(p_val_b, unit=np.array([20, 21], np.int64), score=np.array([0.5, 0.2], np.float32))
        np.savez(p_test_b, unit=np.array([10, 11], np.int64), score=np.array([0.5, 0.1], np.float32))
        with self.assertRaisesRegex(AssertionError, r"窗口 val.*seed 0: 1/3"):
            H.evaluate(sd_b, [p_val_b, p_test_b], B=0, quiet=True)

        # (c) 分数齐全的空子集（val/test 没有 cross/iso pair）-> 正常返回 None + warn，不报错
        np.savez(p_val_b, unit=np.array([20, 21, 22], np.int64), score=np.array([0.5, 0.2, 0.3], np.float32))
        res = H.evaluate(sd_b, [p_val_b, p_test_b], B=0, quiet=True)
        self.assertIsNone(res["metrics"]["val"]["cross_auc"]["point"])
        self.assertIn("warn", res["metrics"]["val"]["cross_auc"])
        self.assertIsNone(res["metrics"]["val"]["iso_cross_auc"]["point"])

    def test_c_strict_iso_norm_nonempty(self):
        """C: 规范化后为空的 URL（如 ?utm=1）不计入 strict_iso_cross_auc。"""
        val_rows = [
            ["cross", 20, 21, "?utm=1", "https://other.example/p", "c1", "c2", "20261015", "20261015", "1", "1"],
            ["cross", 21, 22, "?utm=1", "", "c2", "c3", "20261015", "20261015", "1", "0"],
            ["cross", 23, 24, "https://u1.example/a", "https://u2.example/b", "c4", "c5", "20261015", "20261015", "1", "1"],
            ["cross", 24, 23, "https://u2.example/b", "https://u1.example/a", "c5", "c4", "20261015", "20261015", "1", "0"],
        ]
        sd = self._write_mini_split("c_strict_iso", val_rows, val_rows)
        win = H.read_pairs(os.path.join(sd, "val_pairs.csv"))
        masks = H.metric_masks(win, {"https://seen.example/a"})
        self.assertEqual(masks["strict_iso_cross_auc"].tolist(), [False, False, True, True])
        p_val = os.path.join(sd, "scores_val.npz")
        p_test = os.path.join(sd, "scores_test.npz")
        np.savez(p_val, unit=np.array([20, 21, 22, 23, 24], np.int64), score=np.array([0.1, 0.2, 0.3, 0.9, 0.1], np.float32))
        np.savez(p_test, unit=np.array([20, 21, 22, 23, 24], np.int64), score=np.array([0.1, 0.2, 0.3, 0.9, 0.1], np.float32))
        res = H.evaluate(sd, [p_val, p_test], B=0, quiet=True)
        self.assertEqual(res["metrics"]["val"]["strict_iso_cross_auc"]["n_pairs"], 2)

    def test_d_load_scores_non_integer_unit(self):
        """D: 非整数 unit（如 [0.9, 1.9]）在 load_scores 时必须抛错，整数 unit 正常通过。"""
        bad_p = os.path.join(self.tmp, "bad_float_unit.npz")
        np.savez(bad_p, unit=np.array([0.9, 1.9], dtype=np.float64), score=np.array([0.1, 0.2], dtype=np.float32))
        with self.assertRaises(AssertionError):
            H.load_scores([bad_p])
        ok_p = os.path.join(self.tmp, "ok_int_unit.npz")
        np.savez(ok_p, unit=np.array([0, 1], dtype=np.int64), score=np.array([0.1, 0.2], dtype=np.float32))
        sc = H.load_scores([ok_p])
        self.assertEqual(sorted(sc[0]), [0, 1])


if __name__ == "__main__":
    unittest.main()
