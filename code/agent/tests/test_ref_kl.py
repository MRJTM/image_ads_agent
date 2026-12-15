"""Unit tests for true reference-model KL (RL_REF_KL=1) in GRPOTrainer."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from unittest import mock

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
RL_DIR = os.path.join(REPO, "code", "agent")

import torch  # noqa: E402
from code.agent.trainer import planner_policy_trainer  # noqa: E402
from code.agent.eval import metrics  # noqa: E402


class _FakePolicy:
    def __init__(self, ref_offset: float = -1.0, logprob_batch: bool = True):
        self.torch = torch
        self.device = "cpu"
        self.logprob_batch = logprob_batch
        self.theta = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
        self.ref_offset = float(ref_offset)
        self.ref_calls = 0

    def trainable_parameters(self):
        return [self.theta]

    def train(self):
        pass

    def eval(self):
        pass

    def completion_logprobs(self, inputs, token_ids):
        return self.theta[:len(token_ids)]

    def completion_logprobs_batch(self, inputs, token_ids_list):
        return [self.theta[:len(t)] for t in token_ids_list]

    def ref_completion_logprobs(self, inputs, token_ids):
        self.ref_calls += 1
        return torch.full((len(token_ids),), self.ref_offset, dtype=torch.float32)

    def ref_completion_logprobs_batch(self, inputs, token_ids_list):
        self.ref_calls += 1
        return [
            torch.full((len(t),), self.ref_offset, dtype=torch.float32)
            for t in token_ids_list
        ]


class TestRefKL(unittest.TestCase):
    def _bundle(self):
        return {
            "inputs": {"input_ids": torch.zeros((1, 2), dtype=torch.long)},
            "samples": [
                {"token_ids": [1, 2, 3], "old_logprobs": [0.0, 0.0, 0.0]},
                {"token_ids": [4, 5, 6], "old_logprobs": [0.0, 0.0, 0.0]},
            ],
        }

    def test_default_off_matches_old_lp_zero_kl(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(
            os.environ, {"RL_REF_KL": "0"}
        ):
            pol = _FakePolicy(ref_offset=-1.5)
            tr = planner_policy_trainer.GRPOTrainer(pol, None, td, lr=1e-3, kl_coef=0.1)
            # Zero advantage + new_lp == old_lp -> loss must be 0 when ref_kl=0
            res = tr._case_loss(self._bundle(), [1.0, 1.0], [True, True], 1.0)
            self.assertEqual(pol.ref_calls, 0)
            self.assertAlmostEqual(res["loss"], 0.0, places=6)

    def test_ref_kl_on_pulls_toward_ref_even_when_new_equals_old(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(
            os.environ, {"RL_REF_KL": "1"}
        ):
            pol = _FakePolicy(ref_offset=-1.0)
            tr = planner_policy_trainer.GRPOTrainer(pol, None, td, lr=1e-3, kl_coef=0.1)
            metrics.install_ratio_tap()
            metrics._TAP.reset()
            # Zero advantage + new_lp == old_lp == 0, ref_lp == -1.0
            res = tr._case_loss(self._bundle(), [1.0, 1.0], [True, True], 1.0)
            self.assertEqual(pol.ref_calls, 1)
            # k3(-1.0) = exp(-1) - (-1) - 1 = exp(-1) ~= 0.367879
            expected_kl = float(torch.exp(torch.tensor(-1.0)).item())
            self.assertAlmostEqual(res["loss"], 0.1 * expected_kl, places=5)
            # Gradient on theta[:3] must be positive (pushing theta down toward -1.0)
            self.assertTrue(bool((pol.theta.grad[:3] > 0).all()))
            tap = metrics._TAP.summary()
            self.assertAlmostEqual(tap["kl"], expected_kl, places=4)


if __name__ == "__main__":
    unittest.main()
