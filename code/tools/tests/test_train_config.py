"""Unit tests for code.tools.train_config."""

import argparse
import os
import tempfile
import unittest

import yaml

from code.tools.train_config import (
    SECTIONS,
    apply_config,
    find_config_path,
    flatten_config,
    load_train_config,
    resolved_config_yaml,
)


def _make_parsers():
    ap = argparse.ArgumentParser(prog="test")
    ap.add_argument("--config", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--inputs", choices=["both", "img", "plan"], default="both")
    ap.add_argument("--use-amp", action="store_true", default=False)
    ap.add_argument("--no-cache", action="store_false", default=True, dest="cache")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--tags", nargs="*", default=[])
    ap.add_argument("--eval-every", type=int, default=50)

    sub = ap.add_subparsers(dest="cmd")
    p_train = sub.add_parser("train")
    p_train.add_argument("--out", default="")
    p_train.add_argument("--dropout", type=float, default=0.1)

    p_score = sub.add_parser("score")
    p_score.add_argument("--out", default="")
    return ap, p_train, p_score


class TestFindConfigPath(unittest.TestCase):
    def test_find_config_path_absent(self):
        self.assertIsNone(find_config_path(["--lr", "1e-4"]))

    def test_find_config_path_space_and_equals(self):
        self.assertEqual(find_config_path(["--lr", "1", "--config", "a.yaml"]), "a.yaml")
        self.assertEqual(find_config_path(["--config=b.yaml", "--lr", "1"]), "b.yaml")

    def test_find_config_path_missing_value_raises(self):
        for argv in (["--config"], ["--config", "--other"], ["--config="]):
            with self.assertRaises(SystemExit):
                find_config_path(argv)

    def test_find_config_path_duplicate_raises(self):
        for argv in (
            ["--config", "a.yaml", "--config", "b.yaml"],
            ["--config=a.yaml", "--config", "b.yaml"],
            ["--config", "a.yaml", "--config=b.yaml"],
        ):
            with self.assertRaises(SystemExit):
                find_config_path(argv)


class TestLoadAndFlatten(unittest.TestCase):
    def _write_tmp(self, content: str) -> str:
        fd, path = tempfile.mkstemp(suffix=".yaml")
        os.close(fd)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        self.addCleanup(lambda: os.path.exists(path) and os.remove(path))
        return path

    def test_valid_load(self):
        p = self._write_tmp("train:\n  steps: 500\n  lr: 1.0e-4\n")
        cfg = load_train_config(p)
        self.assertEqual(cfg, {"train": {"steps": 500, "lr": 1e-4}})
        self.assertEqual(SECTIONS, ("dataset", "model", "train", "eval", "out", "parallel"))

    def test_missing_file_raises(self):
        with self.assertRaises(SystemExit) as ctx:
            load_train_config("/nonexistent/path/to/cfg.yaml")
        self.assertIn("/nonexistent/path/to/cfg.yaml", str(ctx.exception))

    def test_empty_file_raises(self):
        p = self._write_tmp("")
        with self.assertRaises(SystemExit) as ctx:
            load_train_config(p)
        self.assertIn(p, str(ctx.exception))

    def test_non_mapping_root_raises(self):
        p = self._write_tmp("- a\n- b\n")
        with self.assertRaises(SystemExit):
            load_train_config(p)

    def test_unknown_section_raises(self):
        p = self._write_tmp("bogus:\n  x: 1\n")
        with self.assertRaises(SystemExit) as ctx:
            load_train_config(p)
        self.assertIn("bogus", str(ctx.exception))

    def test_non_mapping_section_raises(self):
        p = self._write_tmp("train: 123\n")
        with self.assertRaises(SystemExit):
            load_train_config(p)

    def test_duplicate_key_across_sections_raises(self):
        cfg = {"train": {"lr": 1e-4}, "eval": {"lr": 1e-5}}
        with self.assertRaises(SystemExit) as ctx:
            flatten_config(cfg)
        self.assertIn("lr", str(ctx.exception))


class TestApplyAndResolve(unittest.TestCase):
    def test_type_conversion_and_required_relaxed(self):
        ap, p_train, p_score = _make_parsers()
        cfg = {
            "train": {"lr": "2e-4", "steps": "300", "use_amp": True},
            "eval": {"eval_every": 25},
            "out": {"out": "/tmp/run1"},
        }
        applied = apply_config(cfg, ap, p_train, p_score, source="test.yaml")
        self.assertAlmostEqual(applied["lr"], 2e-4)
        self.assertEqual(applied["steps"], 300)
        self.assertIs(applied["use_amp"], True)

        args = ap.parse_args(["train"])
        self.assertEqual(args.out, "/tmp/run1")
        self.assertAlmostEqual(args.lr, 2e-4)
        self.assertEqual(args.steps, 300)
        self.assertTrue(args.use_amp)
        self.assertEqual(args.eval_every, 25)

    def test_store_true_and_store_false(self):
        ap, _, _ = _make_parsers()
        cfg = {
            "train": {"use_amp": True, "no_cache": False},
            "out": {"out": "/tmp/x"},
        }
        apply_config(cfg, ap, source="test.yaml")
        args = ap.parse_args([])
        self.assertTrue(args.use_amp)
        self.assertFalse(args.cache)

        ap2, _, _ = _make_parsers()
        with self.assertRaises(SystemExit):
            apply_config({"train": {"use_amp": "yes"}}, ap2, source="test.yaml")

    def test_choices_validation(self):
        ap, _, _ = _make_parsers()
        with self.assertRaises(SystemExit) as ctx:
            apply_config({"dataset": {"inputs": "invalid"}}, ap, source="test.yaml")
        self.assertIn("invalid", str(ctx.exception))

    def test_nargs_list_and_scalar_wrapping(self):
        ap, _, _ = _make_parsers()
        cfg = {
            "train": {"seeds": 7, "tags": ["a", "b"]},
            "out": {"out": "/tmp/x"},
        }
        applied = apply_config(cfg, ap, source="test.yaml")
        self.assertEqual(applied["seeds"], [7])
        self.assertEqual(applied["tags"], ["a", "b"])
        args = ap.parse_args([])
        self.assertEqual(args.seeds, [7])
        self.assertEqual(args.tags, ["a", "b"])

    def test_unknown_key_lists_valid_keys(self):
        ap, p_train, _ = _make_parsers()
        with self.assertRaises(SystemExit) as ctx:
            apply_config({"train": {"nonexistent_param": 1}}, ap, p_train, source="test.yaml")
        msg = str(ctx.exception)
        self.assertIn("nonexistent_param", msg)
        self.assertIn("dropout", msg)
        self.assertIn("eval_every", msg)

    def test_multi_parser_same_dest_and_cli_override(self):
        ap, p_train, p_score = _make_parsers()
        cfg = {
            "model": {"dropout": 0.3},
            "train": {"steps": 1000},
            "out": {"out": "/tmp/from_yaml"},
        }
        argv_train = ["--steps", "42", "train", "--dropout", "0.5"]
        apply_config(cfg, ap, p_train, p_score, source="test.yaml", argv=argv_train)

        args_train = ap.parse_args(argv_train)
        self.assertEqual(args_train.out, "/tmp/from_yaml")
        self.assertAlmostEqual(args_train.dropout, 0.5)
        self.assertEqual(args_train.steps, 42)

        resolved_text = resolved_config_yaml(cfg, args_train, ap, p_train, p_score)
        resolved = yaml.safe_load(resolved_text)
        self.assertEqual(resolved["train"]["steps"], 42)
        self.assertAlmostEqual(resolved["model"]["dropout"], 0.5)
        self.assertEqual(resolved["out"]["out"], "/tmp/from_yaml")

        ap2, p_train2, p_score2 = _make_parsers()
        apply_config(cfg, ap2, p_train2, p_score2, source="test.yaml", argv=["score"])
        args_score = ap2.parse_args(["score"])
        self.assertEqual(args_score.out, "/tmp/from_yaml")

    def test_find_config_path_unblocks_required_arg(self):
        argv = ["--config", "dummy.yaml"]
        self.assertEqual(find_config_path(argv), "dummy.yaml")
        ap, p_train, p_score = _make_parsers()
        cfg = {"out": {"out": "/from_yaml"}}
        apply_config(cfg, ap, p_train, p_score, source="dummy.yaml", argv=argv)
        args = ap.parse_args(argv)
        self.assertEqual(args.out, "/from_yaml")

    def test_parent_cli_not_overwritten_by_subparser_yaml_default(self):
        ap, p_train, p_score = _make_parsers()
        cfg = {"out": {"out": "/yaml"}}
        argv = ["--out", "/cli", "train"]
        apply_config(cfg, ap, p_train, p_score, source="test.yaml", argv=argv)
        args = ap.parse_args(argv)
        self.assertEqual(args.out, "/cli")

    def test_resolved_config_yaml_dest_mismatch_and_active_subcommand(self):
        ap = argparse.ArgumentParser(prog="test")
        ap.add_argument("--plan-dir", dest="plan_dir_path", default="/default_plan")
        ap.add_argument("--deterministic", action="store_true", default=True)
        ap.add_argument("--no-deterministic", action="store_false", dest="deterministic")
        sub = ap.add_subparsers(dest="cmd")
        p_train = sub.add_parser("train")
        p_train.add_argument("--dropout", type=float, default=0.1)
        p_score = sub.add_parser("score")
        p_score.add_argument("--ckpt", default="a.pt")

        cfg = {
            "dataset": {"plan_dir": "/from_yaml", "no_deterministic": True},
            "model": {"dropout": 0.3},
            "out": {"ckpt": "b.pt"},
        }
        argv = ["--plan-dir", "/from_cli", "--no-deterministic", "train"]
        apply_config(cfg, ap, p_train, p_score, source="test.yaml", argv=argv)
        args = ap.parse_args(argv)
        resolved = yaml.safe_load(resolved_config_yaml(cfg, args, ap, p_train, p_score))
        self.assertEqual(resolved["dataset"]["plan_dir"], "/from_cli")
        self.assertIs(resolved["dataset"]["no_deterministic"], False)
        self.assertAlmostEqual(resolved["model"]["dropout"], 0.3)
        self.assertNotIn("out", resolved)


if __name__ == "__main__":
    unittest.main()
