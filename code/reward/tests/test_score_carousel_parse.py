#!/usr/bin/env python3
"""CPU-only smoke tests for score_carousel.py / per-image badcase parsing.

Run:
  python3 -m unittest discover -s code/reward/tests -t . -v

These tests never load Qwen/CLIP: a fake backend exercises the contract and
the parsing/backfill paths end to end.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from code.reward.badcase.inference import rubric
import code.reward.score_carousel as sc


class FakeBackend:
    """Mimics QwenBackend.evaluate_per_image for parser/contract tests."""

    def __init__(self, payload: dict):
        self.payload = payload
        self.last_sample = None

    def evaluate_per_image(self, sample):
        self.last_sample = sample
        return dict(self.payload)


def _png(path: Path, color=(200, 30, 30)) -> Path:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (768, 1344), color).save(path)
    return path


class PerImageParseTest(unittest.TestCase):
    def test_clean_json_fenced(self):
        text = """```json
{"score": 0.9, "codes": ["B4"],
 "per_image": {"img1": [{"type": "B4", "severity": "S2",
                          "evidence": "左上角价格文案渲染成 5ALE"}], "img2": []},
 "reason": "img1 文字乱码"}
```"""
        out = rubric.parse_per_image_output(text, n_images=2)
        self.assertEqual(out["codes"], ["B4"])
        self.assertEqual(out["score"], 0.9)
        self.assertEqual(out["per_image"]["img1"][0]["type"], "B4")
        self.assertEqual(out["per_image"]["img2"], [])
        self.assertIn("文字乱码", out["reason"])
        self.assertFalse(out["extreme"])

    def test_noisy_keys_and_rule_score(self):
        # Prefix prose, key variants, an invalid code, missing severity, model
        # score disagrees with the product rule (1 - 0.1*2 = 0.8).
        text = """好的，审核结果如下：
{"score": 0.95,
 "codes": ["B4", "A2", "Z9"],
 "per_image": {
   "1": [{"type": "B4", "evidence": "价格文案渲染成 5ALE"},
         {"type": "A2", "severity": "S1", "evidence": "表带颜色由银变成黑"}],
   "image_2": "A2 参考图是黑色，候选图变成白色"
 },
 "reason": "A2 细节不一致；B4 文字乱码"}
希望有帮助。"""
        out = rubric.parse_per_image_output(text, n_images=2)
        self.assertEqual(out["codes"], ["A2", "B4"])
        self.assertAlmostEqual(out["score"], 0.8)
        self.assertTrue(out["score_rule_adjusted"])
        self.assertEqual(out["per_image"]["img1"][0]["severity"], "S2")  # default
        self.assertEqual(out["per_image"]["img2"][0]["type"], "A2")
        self.assertEqual(out["per_image"]["img2"][0]["severity"], "S1")

    def test_flat_defect_list(self):
        text = json.dumps({
            "score": 1.0,
            "per_image": [
                {"img": "img2", "type": "B3", "severity": "S2",
                 "evidence": "整图模糊、有压缩块"},
            ],
            "reason": "只有 img2 有图像质量差",
        })
        out = rubric.parse_per_image_output(text, n_images=3)
        self.assertEqual(sorted(out["per_image"]), ["img1", "img2", "img3"])
        self.assertEqual(out["per_image"]["img1"], [])
        self.assertEqual(out["per_image"]["img2"][0]["type"], "B3")
        self.assertEqual(out["codes"], ["B3"])

    def test_extreme_type_forces_zero(self):
        text = json.dumps({
            "score": 0.9,
            "per_image": {"img1": [
                {"type": "C2", "severity": "S0", "evidence": "价格 $19.9 写成 $9.9"}]},
            "reason": "价格错误",
        })
        out = rubric.parse_per_image_output(text, n_images=1)
        self.assertTrue(out["extreme"])
        self.assertEqual(out["score"], 0.0)

    def test_hallucinated_extra_image_key_dropped(self):
        # Only 2 candidates were sent; img3 must not leak into per_image or
        # codes.  Top-level codes are ignored once per-image rows exist.
        text = json.dumps({
            "score": 0.7,
            "codes": ["B4", "A2"],
            "per_image": {
                "img1": [{"type": "B4", "evidence": "价格文案乱码"}],
                "img2": [],
                "img3": [{"type": "A2", "evidence": "不存在的第三张图"}],
            },
            "reason": "…",
        })
        out = rubric.parse_per_image_output(text, n_images=2)
        self.assertEqual(sorted(out["per_image"]), ["img1", "img2"])
        self.assertEqual(out["codes"], ["B4"])
        self.assertEqual(out["score"], 0.9)

    def test_missing_per_image_falls_back_to_top_codes(self):
        text = json.dumps({"score": 1.0, "codes": ["B6"], "reason": "版式拥挤"})
        out = rubric.parse_per_image_output(text, n_images=2)
        self.assertEqual(out["per_image"], {"img1": [], "img2": []})
        self.assertEqual(out["codes"], ["B6"])
        self.assertEqual(out["score"], 0.9)

    def test_truncated_tail_salvaged(self):
        # max_new_tokens cut the evidence string and the closing braces.
        raw = (
            '{"score": 0.8, "codes": ["B4"], "per_image": {"img1": '
            '[{"type": "B4", "severity": "S2", "evidence": "价格文案渲染成 5AL'
        )
        out = rubric.parse_per_image_output(raw, n_images=2)
        self.assertEqual(out["per_image"]["img1"][0]["type"], "B4")
        self.assertTrue(out["per_image"]["img1"][0]["evidence"].endswith("5AL"))
        self.assertEqual(out["per_image"]["img2"], [])
        self.assertEqual(out["score"], 0.9)

    def test_invalid_output_raises(self):
        with self.assertRaises(ValueError):
            rubric.parse_per_image_output("模型只输出了一段解释，没有 JSON", n_images=1)


class ScoreBadcaseContractTest(unittest.TestCase):
    def test_fake_backend_contract(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            imgs = [_png(d / "img1.png"), _png(d / "img2.png", (20, 20, 200))]
            payload = {
                "score": 0.8,
                "codes": ["B4"],
                "per_image": {
                    "img1": [{"type": "B4", "severity": "S2", "evidence": "价格排版乱码"}],
                    "img2": [],
                },
                "reason": "img1 文字乱码",
            }
            fake = FakeBackend(payload)
            case = {
                "carousel_id": "123",
                "query": "q",
                "product": {"name": "P", "brand": "B"},
                "reference_images": [],
            }
            out = sc.score_badcase(case, [str(p) for p in imgs], backend=fake)
            self.assertEqual(set(out), {"score", "codes", "per_image", "reason"})
            self.assertEqual(out["per_image"]["img1"][0]["type"], "B4")
            self.assertEqual(out["per_image"]["img2"], [])
            self.assertEqual(fake.last_sample["candidate_keys"], ["img1", "img2"])
            self.assertEqual(len(fake.last_sample["candidate_images"]), 2)

    def test_missing_image_returns_error_not_zero(self):
        out = sc.score_badcase({"carousel_id": "x"}, ["/does/not/exist.png"],
                               backend=FakeBackend({}))
        self.assertIsNone(out["score"])
        self.assertIn("error", out)
        self.assertEqual(out["per_image"], {"img1": []})

    def test_score_case_shape_with_monkeypatch(self):
        old_ctr, old_rel = sc.score_ctr, sc.score_relevance
        sc.score_ctr = lambda case, paths, **kw: {"score": 0.42, "note": "同广告内相对分"}
        sc.score_relevance = lambda case, paths, **kw: {"score": 0.81, "label": "高相关"}
        try:
            with tempfile.TemporaryDirectory() as td:
                img = _png(Path(td) / "img1.png")
                fake = FakeBackend({"score": 1.0, "codes": [], "per_image": {"img1": []},
                                    "reason": ""})
                out = sc.score_case({"carousel_id": "1"}, [str(img)],
                                    badcase_backend=fake)
            self.assertEqual(set(out), {"ctr", "relevance", "badcase"})
            self.assertEqual(out["ctr"], {"score": 0.42, "note": "同广告内相对分"})
            self.assertEqual(out["relevance"], {"score": 0.81, "label": "高相关"})
            self.assertEqual(set(out["badcase"]),
                             {"score", "codes", "per_image", "reason"})
        finally:
            sc.score_ctr, sc.score_relevance = old_ctr, old_rel


class BatchBackfillTest(unittest.TestCase):
    def test_run_dir_backfill_skips_existing_and_force(self):
        old = sc.score_case
        calls = []

        def fake_score(case, paths, *, judge="qwen27b", badcase_backend=None):
            calls.append((case.get("carousel_id"), len(paths)))
            return {
                "ctr": {"score": 0.1, "note": "同广告内相对分"},
                "relevance": {"score": 0.5, "label": "中相关"},
                "badcase": {"score": 1.0, "codes": [],
                            "per_image": {f"img{i}": [] for i in range(1, len(paths) + 1)},
                            "reason": ""},
            }

        sc.score_case = fake_score
        try:
            with tempfile.TemporaryDirectory() as td:
                run = Path(td)
                for cid in ("111", "222"):
                    (run / cid).mkdir()
                    _png(run / cid / "img1.png")
                    _png(run / cid / "img2.png", (10, 200, 10))
                    (run / f"{cid}.json").write_text(json.dumps({
                        "carousel_id": cid,
                        "imgs": {f"img{i}": {"image": str(run / cid / f"img{i}.png")}
                                 for i in (1, 2)},
                    }), encoding="utf-8")
                # Pre-fill one case: it must be skipped without --force.
                pre = json.loads((run / "222.json").read_text(encoding="utf-8"))
                pre["rewards"] = {"ctr": {"score": 9.9, "note": "keep"}}
                (run / "222.json").write_text(json.dumps(pre), encoding="utf-8")

                rc = sc.main(["--run-dir", str(run), "--judge", "none", "--workers", "2"])
                self.assertEqual(rc, 0)
                self.assertEqual(sorted(calls), [("111", 2)])
                d1 = json.loads((run / "111.json").read_text(encoding="utf-8"))
                self.assertEqual(d1["rewards"]["ctr"]["score"], 0.1)
                d2 = json.loads((run / "222.json").read_text(encoding="utf-8"))
                self.assertEqual(d2["rewards"]["ctr"]["score"], 9.9)

                calls.clear()
                rc = sc.main(["--run-dir", str(run), "--judge", "none", "--force",
                              "--workers", "1"])
                self.assertEqual(rc, 0)
                self.assertEqual(sorted(calls), [("111", 2), ("222", 2)])
        finally:
            sc.score_case = old


class CaseResolutionTest(unittest.TestCase):
    def test_t1_json_merged_with_cases_json(self):
        old_idx = dict(sc._CASES_INDEX_CACHE)
        sc._CASES_INDEX_CACHE.clear()
        try:
            with tempfile.TemporaryDirectory() as td:
                cases = Path(td) / "cases.json"
                cases.write_text(json.dumps({
                    "https://x": {"carousel_id": "777", "query": "orig q",
                                  "product": {"name": "Widget"},
                                  "reference_images": [{"local_path": "tmp/benchmark/x.jpg"}]}
                }), encoding="utf-8")
                t1 = {"carousel_id": "777", "query": "new q",
                      "imgs": {"img1": {"prompt": "p", "image": "/x/img1.png"}}}
                merged = sc._resolve_case(t1, cases)
                self.assertEqual(merged["product"], {"name": "Widget"})
                self.assertEqual(merged["query"], "new q")
                self.assertEqual(merged["imgs"], t1["imgs"])
        finally:
            sc._CASES_INDEX_CACHE.clear()
            sc._CASES_INDEX_CACHE.update(old_idx)


if __name__ == "__main__":
    unittest.main()
