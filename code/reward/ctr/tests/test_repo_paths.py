"""Regression tests for repository root and default paths across all code/reward/ctr modules."""

import importlib
import os
import re
import unittest
from pathlib import Path

from code.paths import BENCH, CACHE, MODELS, OUTPUT, REPO_ROOT, TMP, repo_path

SEVEN_FIXED_MODULES = [
    ("code.reward.ctr.data.make_labels_folds_v2", ("REPO", "FEED")),
    ("code.reward.ctr.data.make_labels_folds_v3", ("REPO",)),
    ("code.reward.ctr.data.prepare_data", ("REPO_ROOT", "DEFAULT_PAIRS", "DEFAULT_OUT")),
    ("code.reward.ctr.data.refetch_missing_urls", ("REPO_ROOT", "DEFAULT_OUT", "DEFAULT_EMB")),
    ("code.reward.ctr.eval.eval_common", ("REPO_ROOT", "RUNS")),
    ("code.reward.ctr.inference.infer", ("REPO_ROOT", "DEFAULT_PAIRS", "DEFAULT_CACHE", "RUNS_DIR")),
    ("code.reward.ctr.train.train_ctr_rm_v1", ("REPO_ROOT", "DEFAULT_PAIRS", "DEFAULT_CACHE", "RUNS_DIR")),
]

PATH_ATTR_RE = re.compile(r"^(REPO|REPO_ROOT|ROOT|DEFAULT_.*|RUNS.*|OUT.*|DATA|FEED|FOLDS|SPLIT_DIR|V2_EXP|BIG2_CKPT|GEN_DIR)$")


def _discover_ctr_modules():
    ctr_dir = REPO_ROOT / "code" / "reward" / "ctr"
    mods = []
    for py in sorted(ctr_dir.rglob("*.py")):
        rel = py.relative_to(REPO_ROOT)
        if "__pycache__" in rel.parts or py.name == "__init__.py":
            continue
        if "tests" in rel.parts and py.name not in ("test_v5_split.py", "test_gpu_parity.py"):
            continue
        if py.name in ("gpu_heartbeat.py", "make_strict_campaign_split.py"):
            continue
        mods.append(".".join(rel.with_suffix("").parts))
    return mods


class TestRepoPaths(unittest.TestCase):
    def test_code_paths_constants(self):
        expected = Path(__file__).resolve().parents[4]
        self.assertEqual(REPO_ROOT, expected)
        self.assertTrue((REPO_ROOT / "code").is_dir())
        self.assertEqual(TMP, REPO_ROOT / "tmp")
        self.assertEqual(BENCH, TMP / "benchmark")
        self.assertEqual(OUTPUT, TMP / "output")
        self.assertEqual(CACHE, TMP / "cache")
        self.assertEqual(MODELS, TMP / "models")
        self.assertEqual(repo_path("tmp", "output"), OUTPUT)

    def test_seven_fixed_modules(self):
        root_str = str(REPO_ROOT)
        bad_prefix = str(REPO_ROOT / "code")
        for mod_name, attrs in SEVEN_FIXED_MODULES:
            mod = importlib.import_module(mod_name)
            print(f"[test_repo_paths] verified {mod_name}")
            for attr in attrs:
                val = str(getattr(mod, attr))
                self.assertTrue(
                    val == root_str or val.startswith(root_str + os.sep),
                    f"{mod_name}.{attr}={val!r} does not start with {root_str!r}",
                )
                self.assertFalse(
                    val == bad_prefix or val.startswith(bad_prefix + os.sep),
                    f"{mod_name}.{attr}={val!r} erroneously starts with {bad_prefix!r}",
                )

    def test_all_ctr_modules_root_and_default_paths(self):
        root_str = str(REPO_ROOT)
        bad_prefix = str(REPO_ROOT / "code")
        checked = 0
        skipped = []
        for mod_name in _discover_ctr_modules():
            try:
                mod = importlib.import_module(mod_name)
            except ModuleNotFoundError as exc:
                if exc.name and not exc.name.startswith("code"):
                    skipped.append((mod_name, exc.name))
                    continue
                raise
            except SystemExit:
                skipped.append((mod_name, "top-level argparse"))
                continue
            checked += 1
            for attr, raw in vars(mod).items():
                if not PATH_ATTR_RE.match(attr):
                    continue
                if not isinstance(raw, (str, Path)):
                    continue
                val = str(raw)
                if not val or not os.path.isabs(val):
                    continue
                if val.startswith("/mnt/local/"):
                    continue
                self.assertTrue(
                    val == root_str or val.startswith(root_str + os.sep),
                    f"{mod_name}.{attr}={val!r} does not start with {root_str!r}",
                )
                self.assertFalse(
                    val == bad_prefix or val.startswith(bad_prefix + os.sep),
                    f"{mod_name}.{attr}={val!r} erroneously starts with {bad_prefix!r}",
                )
        self.assertGreaterEqual(checked, 55, f"Too few modules checked: {checked}, skipped={skipped}")

    def test_critical_paths_exist(self):
        from code.reward.ctr.data import dataset_v5
        from code.reward.ctr.eval import eval_common, eval_harness_v5
        from code.reward.ctr.inference import infer, score_plan
        from code.reward.ctr.train import train_ctr_rm_v1, train_ctr_rm_v5

        for p in (
            dataset_v5.DATA,
            os.path.join(eval_harness_v5.REPO, eval_harness_v5.DEFAULT_SPLIT),
            train_ctr_rm_v5.OUT_ROOT,
            eval_common.RUNS,
            infer.RUNS_DIR,
            train_ctr_rm_v1.RUNS_DIR,
        ):
            self.assertTrue(os.path.isdir(p), f"Missing dir: {p}")
        self.assertTrue(os.path.isfile(score_plan.DEFAULT_CKPT), score_plan.DEFAULT_CKPT)


if __name__ == "__main__":
    unittest.main()
