"""Unit tests for train_planner_policy.py config_resolved.yaml & find_config_path."""

import os
import tempfile
import unittest
from pathlib import Path

import yaml

from code.agent.train import train_planner_policy as tpp
from code.tools.train_config import find_config_path


class TestTrainPlannerPolicyConfigIntegration(unittest.TestCase):
    def test_resolved_config_yaml_reflects_cli_lr_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc = tpp.main([
                "--config", tpp.DEFAULT_CONFIG,
                "--dry-run", "--dry-run-steps", "1", "--dry-step-seconds", "0.0",
                "--out-root", tmp,
                "--run-name", "test_resolved_run",
                "--lr", "5e-7",
            ])
            self.assertEqual(rc, 0)
            run_dir = Path(tmp) / "test_resolved_run"
            resolved_path = run_dir / "config_resolved.yaml"
            state_path = run_dir / "train_state.json"
            self.assertTrue(resolved_path.is_file())
            self.assertTrue(state_path.is_file())

            with open(resolved_path, "r", encoding="utf-8") as f:
                resolved = yaml.safe_load(f)
            self.assertEqual(
                list(resolved.keys()),
                ["dataset", "model", "train", "parallel", "out"],
            )
            self.assertAlmostEqual(resolved["train"]["lr"], 5e-7)
            self.assertEqual(resolved["out"]["run_name"], "test_resolved_run")

    def test_find_config_path_only_config_no_required_args(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = find_config_path(["--config=" + tpp.DEFAULT_CONFIG])
            self.assertEqual(cfg_path, tpp.DEFAULT_CONFIG)
            rc = tpp.main([
                "--config", tpp.DEFAULT_CONFIG,
                "--dry-run", "--dry-run-steps", "1", "--dry-step-seconds", "0.0",
                "--out-root", tmp,
                "--run-name", "test_only_cfg",
            ])
            self.assertEqual(rc, 0)
            resolved_path = os.path.join(tmp, "test_only_cfg", "config_resolved.yaml")
            self.assertTrue(os.path.isfile(resolved_path))
            with open(resolved_path, "r", encoding="utf-8") as f:
                resolved = yaml.safe_load(f)
            self.assertAlmostEqual(resolved["train"]["lr"], 1e-6)


if __name__ == "__main__":
    unittest.main()
