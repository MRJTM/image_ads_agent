"""Verify relevance YAML configs against train_relevance_rm CLI parser."""

import os
import unittest

from code.reward.relevance.train.train_relevance_rm import build_parser
from code.tools.train_config import apply_config, load_train_config, resolved_config_yaml

CFG_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config",
)


class TestRelevanceConfigs(unittest.TestCase):
    def test_all_yamls_apply_cleanly(self):
        yamls = sorted(f for f in os.listdir(CFG_DIR) if f.endswith(".yaml"))
        self.assertEqual(
            yamls,
            [
                "relevance_rm_finetune.yaml",
                "relevance_rm_fusion.yaml",
                "relevance_rm_hard.yaml",
                "relevance_rm_scale.yaml",
            ],
        )
        for name in yamls:
            path = os.path.join(CFG_DIR, name)
            ap = build_parser()
            cfg = load_train_config(path)
            apply_config(cfg, ap, source=path)
            args = ap.parse_args([])
            out_yaml = resolved_config_yaml(cfg, args)
            self.assertIn("train:", out_yaml)

    def test_cli_overrides_yaml(self):
        path = os.path.join(CFG_DIR, "relevance_rm_finetune.yaml")
        ap = build_parser()
        cfg = load_train_config(path)
        apply_config(cfg, ap, source=path)
        args = ap.parse_args(["--epochs", "5", "--mode", "full"])
        self.assertEqual(args.epochs, 5)
        self.assertEqual(args.mode, "full")
        self.assertAlmostEqual(args.lr, 1e-4)

    def test_no_config_preserves_defaults(self):
        ap = build_parser()
        args = ap.parse_args([])
        self.assertEqual(args.epochs, 2)
        self.assertEqual(args.mode, "lora")
        self.assertEqual(args.fusion, "max")


if __name__ == "__main__":
    unittest.main()
