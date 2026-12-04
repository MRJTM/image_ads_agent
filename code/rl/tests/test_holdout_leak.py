"""P1-1: URL/title/product-disjoint holdout val (code/rl/dataset.py).

Plain unittest (the suite's venv has no pytest); same 9 checks as the
original pytest version (the 4-way parametrized leak test is 4 methods).

Run:
    .venv/bin/python -m unittest code.rl.tests.test_holdout_leak -v
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import dataset  # noqa: E402


def _case(cid, url, title, product="", **kw):
    c = {"carousel_id": cid, "url": url, "original_url": url + "?utm_source=x",
         "final_url": url, "title": title, "product": {"name": product}}
    c.update(kw)
    return c


class HoldoutLeakTest(unittest.TestCase):
    def test_leak_keys_normalise_url_title_product(self):
        k = dataset.leak_keys(_case("1", "https://A.com/p?utm_id=3&ttclid=9",
                                    "  Hello   World ", "Prod X"))
        self.assertEqual(k["url"], {"https://a.com/p"})
        self.assertEqual(k["title"], {"hello world"})
        self.assertEqual(k["product"], {"prod x"})
        empty = dataset.leak_keys({"carousel_id": "2", "product": None})
        self.assertEqual(empty, {"url": set(), "title": set(), "product": set()})

    def _assert_catches(self, kind, train):
        val = [_case("v", "https://a.com/p", "hello world", "Prod X")]
        with self.assertRaises(SystemExit) as e:
            dataset.assert_no_leak([train], val)
        self.assertIn(kind, str(e.exception))

    def test_assert_no_leak_catches_url(self):
        self._assert_catches("url", _case(
            "t", "https://a.com/p?utm_source=tt", "other", "other"))

    def test_assert_no_leak_catches_title(self):
        self._assert_catches("title", _case(
            "t", "https://b.com", "HELLO  world", "other"))

    def test_assert_no_leak_catches_product(self):
        self._assert_catches("product", _case(
            "t", "https://b.com", "other", "prod x"))

    def test_assert_no_leak_catches_carousel_id(self):
        self._assert_catches("carousel_id", _case(
            "v", "https://b.com", "other", "other"))

    def test_assert_no_leak_passes_when_disjoint(self):
        val = [_case("v", "https://a.com/p", "hello", "x")]
        tr = [_case("t", "https://a.com/q", "hello there", "y")]
        ov = dataset.assert_no_leak(tr, val)
        self.assertEqual(set(ov.values()), {0})

    def test_group_cases_transitive(self):
        cs = [_case("1", "https://a.com", "t1", "p1"),
              _case("2", "https://b.com", "t1", "p2"),     # title links to 1
              _case("3", "https://c.com", "t3", "p2"),     # product links to 2
              _case("4", "https://d.com", "t4", "p4")]
        self.assertEqual(dataset.group_cases(cs), [0, 0, 0, 3])

    def test_build_holdout_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            val = {c["carousel_id"]: c for c in [
                _case("v1", "https://a.com", "ta", "pa"),
                _case("v2", "https://a.com", "ta2", "pa2"),    # same URL as v1 -> dup
                _case("v3", "https://c.com", "tc", "pc")]}
            train = {c["carousel_id"]: c for c in [
                _case("t1", "https://a.com?gclid=1", "zz", "zz"),   # url leak
                _case("t2", "https://x.com", "TA2", "zz2"),         # title of dropped dup
                _case("t3", "https://y.com", "y", "PC"),            # product leak
                _case("t4", "https://z.com", "z", "z")]}
            vp, tp = tmp_path / "val.json", tmp_path / "train.json"
            vp.write_text(json.dumps(val))
            tp.write_text(json.dumps(train))
            out = tmp_path / "out"
            meta = dataset.build_holdout(str(vp), str(tp), str(out))
            hold = json.loads((out / "val_holdout_cases.json").read_text())
            kept = json.loads((out / "train_cases_noleak.json").read_text())
            self.assertEqual(list(hold), ["v1", "v3"])
            self.assertEqual(list(kept), ["t4"])
            self.assertEqual(meta["train_removed"],
                             {"any": 3, "url": 1, "title": 1, "product": 1})
            self.assertEqual(meta["dropped_val_group_duplicates"], ["v2"])
            dataset.assert_no_leak(kept.values(), val.values())

    @unittest.skipUnless(os.path.isfile(dataset.HOLDOUT_TRAIN)
                         and os.path.isfile(dataset.HOLDOUT_VAL),
                         "rl_holdout not built")
    def test_real_holdout_files_are_leak_free(self):
        tr = dataset._rows(dataset.load_json(dataset.HOLDOUT_TRAIN))
        va = dataset._rows(dataset.load_json(dataset.HOLDOUT_VAL))
        self.assertGreaterEqual(len(va), 50)
        dataset.assert_no_leak(tr, va)
        # also against the full 100-case source, incl. dropped group duplicates
        dataset.assert_no_leak(tr, dataset._rows(
            dataset.load_json(dataset.VAL_CASES)))


if __name__ == "__main__":
    unittest.main()
