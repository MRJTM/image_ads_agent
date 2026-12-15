#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CTR RM v5 文本底座开关（`--text-encoder {clip,siglip384}`）单测：合成小数据，不读真实特征、不用 GPU。

覆盖：
  - 默认 clip 的默认路径 / 配置宽度与改动前逐字节一致（不新增文件、不改默认口径）；
  - siglip384 三路（plan / OCR / title）指向 20261212 bundle、宽度 1152、`ocr_mask` 与无字图零行严格对齐；
  - 底座 ↔ 宽度不符直接报错（plan / title / clip 配宽特征）；
  - `auto`（合成 / 自定义 npz 内部用）按 npz 实际宽度装载、不做底座校验；
  - 旧 ckpt 的 `V5Config.from_dict`（无 text_encoder 字段）复原为 clip。

跑法：python3 code/reward/ctr/tests/run_v5_tests.py TextEncoder
      或 python3 code/reward/ctr/tests/test_v5_text_encoder.py -v
"""
import os
import shutil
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

BUNDLE_DIR = "20261212_img_text_siglip384"
SIG_DIM = 1152


def _widen(v, dim=SIG_DIM):
    """(..., d) fp16 → (..., dim) fp16（右侧补零；零行语义保持不变）。"""
    v = np.asarray(v, np.float16)
    out = np.zeros(tuple(v.shape[:-1]) + (int(dim),), np.float16)
    out[..., :v.shape[-1]] = v
    return out


def _bundle(paths_in, out_dir, title_dim=SIG_DIM):
    """把合成世界的 plan / OCR / title 特征改写成 SigLIP 形状（1152 维 + ocr_mask 8 槽）。"""
    os.makedirs(out_dir, exist_ok=True)
    plan = np.load(paths_in["plan"])
    ocr = np.load(paths_in["ocr"])
    title = np.load(paths_in["title"])
    np.savez(os.path.join(out_dir, "plan_emb_siglip384.npz"),
             **{k: _widen(plan[k]) for k in plan.files})
    ocr_w, mask = {}, {}
    for k in ocr.files:
        w = _widen(ocr[k])                                    # (n, 1152)
        pad = np.zeros((DS.MAX_IMAGES, SIG_DIM), np.float16)
        pad[:len(w)] = w
        ocr_w[k] = pad
        mask[k] = np.any(pad != 0, axis=1).astype(np.uint8)
    np.savez(os.path.join(out_dir, "ocr_emb_siglip384.npz"), **ocr_w)
    np.savez(os.path.join(out_dir, "ocr_mask_siglip384.npz"), **mask)
    np.savez(os.path.join(out_dir, "title_emb_siglip384.npz"),
             **{k: _widen(title[k], title_dim) for k in title.files})
    return mask


class TestTextEncoderSwitch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="v5_textenc_")
        cls.S = SY.make_synth(cls.tmp, seed=0, n_camp=None)
        cls.paths = SY.synth_paths(cls.S)
        cls.bundle_dir = os.path.join(cls.S["data_dir"], "feature", BUNDLE_DIR)
        cls.mask = _bundle(cls.paths, cls.bundle_dir)
        # 变体文件（不改共享 bundle）：768 维 title / 错位 mask
        with np.load(cls.paths["title"]) as t:
            np.savez(cls.tmp + "/title_768.npz", **{k: _widen(t[k], 768) for k in t.files})
        bad = {k: v.copy() for k, v in cls.mask.items()}
        k0 = sorted(bad)[0]
        bad[k0][0] = 1 - bad[k0][0]                           # 翻一位 → 必须报错
        np.savez(cls.tmp + "/ocr_mask_bad.npz", **bad)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _paths(self, **over):
        """只覆盖合成世界必须覆盖的格子；plan / ocr / title / ocr_mask 走 text_encoder 的默认路径。"""
        p = {k: self.paths[k] for k in ("vision", "tokens", "plan_dir", "ocr_lines")}
        p.update(over)
        return p

    def _data(self, **kw):
        kw.setdefault("inputs", "both")
        kw.setdefault("text", "B")
        kw.setdefault("ocr", True)
        kw.setdefault("vision_encoder", "auto")
        kw.setdefault("vision_mode", "pool")
        kw.setdefault("workers", 1)
        kw.setdefault("qwen_dir", self.S["qwen_dir"])
        kw.setdefault("paths", self._paths())
        return DS.V5Data(data_dir=self.S["data_dir"], split_dir=self.S["split_dir"], **kw)

    # ---------------------------------------------------------------- 默认口径逐位不变
    def test_default_paths_clip_unchanged(self):
        F = os.path.join(self.S["data_dir"], "feature")
        want = {
            "vision": os.path.join(F, "20261211_img_siglip384", "vision_pooled.npz"),
            "plan": os.path.join(F, "20261205_plan_emb_e0-en_b32", "plan_emb_E0_en.npz"),
            "ocr": os.path.join(F, "20261205_ocr_rapidocr", "ocr_emb_l14.npz"),
            "title": os.path.join(F, "20261205_text_embedding_clip-L14", "text_emb_l14.npz"),
            "tokens": os.path.join(F, "20261208_ctr_v5_text_tokens", "qwen3vl_tokens.npz"),
            "plan_dir": os.path.join(F, "20261204_plan_infer_gemini-3.8-flash"),
            "ocr_lines": os.path.join(F, "20261205_ocr_rapidocr", "ocr_lines.jsonl"),
        }
        got = DS.default_paths(self.S["data_dir"])
        self.assertEqual(got, want)                            # 键集合 + 每个路径字面一致
        self.assertEqual(DS.default_paths(self.S["data_dir"], text_encoder="clip"), want)
        self.assertEqual(DS.default_paths(self.S["data_dir"], text_encoder="CLIP-L14"), want)
        self.assertNotIn("ocr_mask", want)                     # clip 不新增任何格子

    def test_config_defaults_clip(self):
        cfg = DS.V5Config()
        self.assertEqual((cfg.text_encoder, cfg.plan_dim, cfg.ocr_dim, cfg.title_dim), ("clip", 512, 768, 768))
        old = {"inputs": "both", "text": "A+B", "vision_encoder": "siglip384", "vision_mode": "dual"}
        self.assertEqual(DS.V5Config.from_dict(old).text_encoder, "clip")     # 旧 ckpt 兼容
        # 底座↔宽度的一致性**不在 V5Config 里**校验（ImgV5Config 继承它做合成宽度消融），
        # 严格校验在真实特征装载处（见 test_clip_width_mismatch_raises / test_siglip_title_width_mismatch_raises）
        self.assertEqual(DS.V5Config(text_encoder="SigLIP-so400m-384").text_encoder, "siglip384")

    def test_norm_text_encoder(self):
        self.assertEqual(DS.norm_text_encoder("SigLIP-so400m-384"), "siglip384")
        self.assertEqual(DS.norm_text_encoder("clipb32"), "clip")
        self.assertEqual(DS.norm_text_encoder("auto"), "auto")
        with self.assertRaisesRegex(ValueError, "text_encoder"):
            DS.norm_text_encoder("bge-m3")

    def test_siglip_default_paths(self):
        p = DS.default_paths(self.S["data_dir"], text_encoder="siglip384")
        F = os.path.join(self.S["data_dir"], "feature", BUNDLE_DIR)
        self.assertEqual(p["plan"], os.path.join(F, "plan_emb_siglip384.npz"))
        self.assertEqual(p["ocr"], os.path.join(F, "ocr_emb_siglip384.npz"))
        self.assertEqual(p["title"], os.path.join(F, "title_emb_siglip384.npz"))
        self.assertEqual(p["ocr_mask"], os.path.join(F, "ocr_mask_siglip384.npz"))
        self.assertEqual(DS.TEXT_ENCODER_DIMS["siglip384"], {"plan": 1152, "ocr": 1152, "title": 1152})

    # ---------------------------------------------------------------- siglip384 装载
    def test_siglip_loads_1152_and_mask_aligned(self):
        D = self._data(text_encoder="siglip384")
        self.assertEqual((D.cfg_plan_dim, D.cfg_ocr_dim, D.cfg_title_dim), (SIG_DIM, SIG_DIM, SIG_DIM))
        self.assertEqual((D.cfg.text_encoder, D.cfg.plan_dim, D.cfg.ocr_dim, D.cfg.title_dim),
                         ("siglip384", SIG_DIM, SIG_DIM, SIG_DIM))
        self.assertEqual(D.stats["plan_sent"]["dim"], SIG_DIM)
        self.assertEqual(D.stats["ocr_sent"]["dim"], SIG_DIM)
        self.assertEqual(D.stats["title"]["dim"], SIG_DIM)
        st = D.stats["ocr_mask"]
        self.assertEqual(st["n_mismatch"], 0)
        self.assertEqual(st["n_slot_with_text"], sum(int(v.sum()) for v in self.mask.values()))
        # 无字图零行被丢掉：有效槽位数 == mask=1 的槽位数
        self.assertEqual(D.stats["ocr_sent"]["n_rows"], st["n_slot_with_text"])
        self.assertEqual(D.ocr_sent.X.shape[1], SIG_DIM)
        self.assertTrue(np.any(D.ocr_sent.X != 0))
        # 与合成世界一致：title 表键（含 [FEED]）都在
        self.assertGreaterEqual(D.stats["title"]["n_titles_in_table"], len(SY.TITLES))
        self.assertEqual(D.stats["title"]["n_fallback_feed"], D.stats["title"]["n_fallback_feed"])  # 仅记录

    def test_siglip_ocr_off_skips_mask(self):
        D = self._data(text_encoder="siglip384", ocr=False)     # OCR 关：不读 OCR / mask
        self.assertNotIn("ocr_mask", D.stats)
        self.assertIsNone(D.ocr_sent)

    def test_clip_width_mismatch_raises(self):
        # 合成 plan 是 8 维：clip 底座要求 512，装载时必须直接报错（不许静默按 8 维跑）
        with self.assertRaisesRegex(ValueError, "text_encoder=clip.*plan.*512"):
            self._data(text_encoder="clip", inputs="plan", text="B", ocr=False, paths=self.paths)

    def test_siglip_title_width_mismatch_raises(self):
        with self.assertRaisesRegex(ValueError, "text_encoder=siglip384.*title.*1152"):
            self._data(text_encoder="siglip384", paths=self._paths(title=self.tmp + "/title_768.npz"))

    def test_siglip_mask_mismatch_raises(self):
        with self.assertRaisesRegex(ValueError, "ocr_mask"):
            self._data(text_encoder="siglip384", paths=self._paths(ocr_mask=self.tmp + "/ocr_mask_bad.npz"))

    def test_auto_reads_width_from_files(self):
        D = self._data(text_encoder="auto", paths=self.paths)       # auto 跟随合成 npz 的实际宽度
        self.assertEqual((D.cfg_plan_dim, D.cfg_ocr_dim, D.cfg_title_dim),
                         (SY.DIMS["plan"], SY.DIMS["ocr"], SY.DIMS["title"]))
        self.assertEqual(D.cfg.text_encoder, "auto")


if __name__ == "__main__":
    unittest.main(verbosity=2)