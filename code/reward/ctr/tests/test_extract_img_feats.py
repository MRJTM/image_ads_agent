"""Unit tests for code/reward/ctr/data/extract_img_feats.py.

CPU-only、不访问网络：覆盖 resize / patch 自适应池化 / 分片 / part 聚合 / merge 审计。
运行：
  python3 -m unittest code.reward.ctr.tests.test_extract_img_feats -v
"""

import json
import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from code.reward.ctr.data import extract_img_feats as E


class TestResize(unittest.TestCase):
    def test_max_side_downscale(self):
        im = Image.new("RGB", (800, 400), (255, 0, 0))
        out = E.resize_max_side(im, 448)
        self.assertEqual(out.size, (448, 224))

    def test_small_image_untouched(self):
        im = Image.new("RGB", (100, 50), (0, 255, 0))
        out = E.resize_max_side(im, 448)
        self.assertEqual(out.size, (100, 50))

    def test_portrait(self):
        im = Image.new("RGB", (300, 900), (0, 0, 255))
        self.assertEqual(E.resize_max_side(im, 448).size, (149, 448))


class TestAdaptivePool(unittest.TestCase):
    def test_bins_16_to_4(self):
        self.assertEqual(E.adaptive_bins(16, 4), [(0, 4), (4, 8), (8, 12), (12, 16)])

    def test_bins_27_to_4(self):
        # torch AdaptiveAvgPool2d: start=floor(i*n/out), end=ceil((i+1)*n/out)
        self.assertEqual(E.adaptive_bins(27, 4), [(0, 7), (6, 14), (13, 21), (20, 27)])

    def test_pool_16_grid_block_means(self):
        tokens = np.arange(16 * 16, dtype=np.float32).reshape(1, 256, 1)
        out = E.adaptive_avg_pool_grid(tokens, 16, 16, out=4)
        self.assertEqual(out.shape, (1, 16, 1))
        grid = np.arange(256, dtype=np.float32).reshape(16, 16)
        expected = [grid[r:r + 4, c:c + 4].mean() for r in range(0, 16, 4) for c in range(0, 16, 4)]
        np.testing.assert_allclose(out[0, :, 0], expected, rtol=1e-6)

    def test_pool_27_grid_regions(self):
        rng = np.random.RandomState(0)
        grid = rng.rand(27, 27, 4).astype(np.float32)
        out = E.adaptive_avg_pool_grid(grid.reshape(1, 729, 4), 27, 27, out=4)
        self.assertEqual(out.shape, (1, 16, 4))
        bins_r = [(0, 7), (6, 14), (13, 21), (20, 27)]
        expected = np.stack(
            [grid[r0:r1, c0:c1, :].mean(axis=(0, 1)) for r0, r1 in bins_r for c0, c1 in bins_r]
        )
        np.testing.assert_allclose(out[0], expected, rtol=1e-6)

    def test_bad_token_count(self):
        with self.assertRaises(ValueError):
            E.adaptive_avg_pool_grid(np.zeros((1, 100, 4)), 16, 16)

    def test_matches_torch_adaptive_pool(self):
        try:
            import torch
        except ImportError:  # pragma: no cover
            self.skipTest("torch not installed")
        x = torch.arange(27 * 27, dtype=torch.float32).reshape(1, 1, 27, 27)
        ref = torch.nn.functional.adaptive_avg_pool2d(x, 4).reshape(1, 16).numpy()[0]
        got = E.adaptive_avg_pool_grid(x.reshape(1, 729, 1).numpy(), 27, 27, 4)[0, :, 0]
        np.testing.assert_allclose(got, ref, rtol=1e-5)


class TestSharding(unittest.TestCase):
    def test_deterministic(self):
        aw = "7670723424691457294"
        self.assertEqual(E.part_index(aw), E.part_index(aw))
        self.assertEqual(E.part_index(aw), E.part_index(int(aw)))

    def test_all_parts_used_and_disjoint(self):
        awemes = [str(10 ** 15 + i) for i in range(5000)]
        shards = E.shard_awemes(awemes, 32)
        self.assertEqual(len(shards), 32)
        self.assertTrue(all(len(s) > 0 for s in shards))
        flat = [a for s in shards for a in s]
        self.assertEqual(sorted(flat), sorted(awemes))
        for i, s in enumerate(shards):
            for a in s:
                self.assertEqual(E.part_index(a), i)

    def test_gpu_filter(self):
        # --gpu i --world 4 只跑 part_idx % 4 == i
        mine = [i for i in range(32) if i % 4 == 2]
        self.assertEqual(mine, [2, 6, 10, 14, 18, 22, 26, 30])


class TestPartArrays(unittest.TestCase):
    def test_stack_and_skip_empty(self):
        enc = {
            "1": {"pooled": [np.zeros(4, np.float16), np.ones(4, np.float16)], "patch4": []},
            "2": {"pooled": [], "patch4": []},
        }
        arrays = E.part_arrays(enc, ["pooled", "patch4"])
        self.assertEqual(list(arrays), ["pooled/1"])
        self.assertEqual(arrays["pooled/1"].shape, (2, 4))
        self.assertEqual(arrays["pooled/1"].dtype, np.float16)


class TestDownloadCache(unittest.TestCase):
    def test_existing_cache_reused_without_network(self):
        with tempfile.TemporaryDirectory() as d:
            p = E.image_path(d, "123", 0)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            Image.new("RGB", (8, 8)).save(p, "JPEG")
            got, ok = E.download_one("123", 0, "http://invalid.invalid/x.jpg", d)
            self.assertTrue(ok)
            self.assertEqual(got, p)


class TestMerge(unittest.TestCase):
    def _make_parts(self, out_dir, num_parts=4):
        parts = os.path.join(out_dir, "parts")
        os.makedirs(parts)
        pooled = {}
        patch = {}
        for i, aw in enumerate(["1", "2", "3"]):
            n = i + 1
            v = np.random.RandomState(i).randn(n, 8).astype(np.float16)
            v = v / np.linalg.norm(v.astype(np.float32), axis=-1, keepdims=True)
            pooled[aw] = v.astype(np.float16)
            patch[aw] = np.random.RandomState(i).randn(n, 16, 8).astype(np.float16)
        for pi in range(num_parts):
            arrays = {}
            for aw, v in pooled.items():
                if E.part_index(aw, num_parts) == pi:
                    arrays[f"pooled/{aw}"] = v
            for aw, v in patch.items():
                if E.part_index(aw, num_parts) == pi:
                    arrays[f"patch4/{aw}"] = v
            np.savez(os.path.join(parts, f"part_{pi:03d}.npz"), **arrays)
        return pooled, patch

    def test_merge_outputs_and_report(self):
        with tempfile.TemporaryDirectory() as out_dir:
            pooled, patch = self._make_parts(out_dir)
            urls = {"1": ["a", "b", "c"], "2": [], "3": ["d"], "4": ["e"]}
            report = E.merge_parts(
                out_dir, ["pooled", "patch4"], urls, encoder_name=None, num_parts=4, keep_parts=True
            )
            with np.load(os.path.join(out_dir, "vision_pooled.npz")) as z:
                self.assertEqual(sorted(z.files), ["1", "2", "3"])
                for aw, v in pooled.items():
                    np.testing.assert_array_equal(z[aw], v)
            with np.load(os.path.join(out_dir, "vision_patch4.npz")) as z:
                for aw, v in patch.items():
                    self.assertEqual(z[aw].shape, (v.shape[0], 16, 8))
                    np.testing.assert_array_equal(z[aw], v)
            rp = report["readouts"]["pooled"]
            self.assertEqual(rp["aweme"], 3)
            self.assertEqual(rp["rows"], 1 + 2 + 3)
            self.assertEqual(rp["nan_or_inf"], 0)
            self.assertEqual(rp["shape_bad"], 0)
            self.assertAlmostEqual(rp["norm_mean"], 1.0, places=2)
            # 覆盖率：3/4 aweme，6 行 / (3+0+1+1)
            self.assertAlmostEqual(rp["coverage_aweme"], 0.75)
            self.assertAlmostEqual(rp["coverage_img"], 6 / 5)
            with open(os.path.join(out_dir, "merge_report.json")) as f:
                on_disk = json.load(f)
            self.assertEqual(on_disk["readouts"]["pooled"]["aweme"], 3)
            self.assertTrue(os.path.isdir(os.path.join(out_dir, "parts")))

    def test_merge_removes_parts_by_default(self):
        with tempfile.TemporaryDirectory() as out_dir:
            self._make_parts(out_dir)
            E.merge_parts(out_dir, ["pooled"], {"1": ["a"]}, num_parts=4)
            self.assertFalse(os.path.exists(os.path.join(out_dir, "parts")))

    def test_merge_missing_part_raises(self):
        with tempfile.TemporaryDirectory() as out_dir:
            self._make_parts(out_dir, num_parts=4)
            os.remove(os.path.join(out_dir, "parts", "part_003.npz"))
            with self.assertRaises(RuntimeError):
                E.merge_parts(out_dir, ["pooled"], {"1": ["a"]}, num_parts=4)


class TestCliHelpers(unittest.TestCase):
    def test_parse_readouts(self):
        self.assertEqual(E.parse_readouts("pooled"), ["pooled"])
        self.assertEqual(E.parse_readouts("patch4"), ["patch4"])
        self.assertEqual(E.parse_readouts("both"), ["pooled", "patch4"])
        with self.assertRaises(Exception):
            E.parse_readouts("nope")

    def test_aweme_filter_formats(self):
        with tempfile.TemporaryDirectory() as d:
            p1 = os.path.join(d, "a.json")
            with open(p1, "w") as f:
                json.dump(["1", "2"], f)
            self.assertEqual(E.load_aweme_filter(p1), ["1", "2"])
            p2 = os.path.join(d, "b.txt")
            with open(p2, "w") as f:
                f.write("3\n4\n")
            self.assertEqual(E.load_aweme_filter(p2), ["3", "4"])


if __name__ == "__main__":
    unittest.main()