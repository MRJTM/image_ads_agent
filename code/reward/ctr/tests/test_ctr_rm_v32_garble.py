"""CPU unit tests for CTR RM v3.2 garble margin sign convention (G = s(garbled) - s(clean)).

Verifies without external data or GPU (using a stub scorer):
  1. When s(garbled) <= s(clean) - m * sigma0 (i.e. G <= -m * sigma0), garble loss == 0 and grad == 0.
  2. When s(garbled) > s(clean) - m * sigma0 (i.e. G > -m * sigma0), garble loss > 0, matches
     garble_w * (G / sigma0 + m)^2, increases strictly monotonically with G, and gradients push G down.
  3. hard_weights() boosts only pairs with G > -m * sigma0, with boosted/unboosted weight ratio == 1 + boost.
  4. End-of-training margins.json diagnostic evaluates (A, B) in (garbled, clean) order so lg = G / sigma0.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from code.reward.ctr.model import ctr_rm_v3_2 as m32
from code.reward.ctr.train import train_ctr_rm_v3_2 as T32


class _StubScorer(nn.Module):
    """Minimal scorer returning `vals + is_garbled * g_shift` and recording eval calls."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(768))
        self.U = None
        self.g_shift = nn.Parameter(torch.tensor(0.0))
        self.score_calls = []

    def score(self, vals, is_garbled):
        out = vals + is_garbled * self.g_shift
        self.score_calls.append((self.training, vals.detach().clone(), is_garbled.detach().clone()))
        return out


class _StubData:
    """Minimal data container compatible with `train_ctr_rm_v3_2.run_one` on CPU."""

    def __init__(self):
        self.dev = torch.device("cpu")
        self.d = SimpleNamespace(
            n_units=2,
            p_ua=np.array([0], dtype=np.int64),
            p_ub=np.array([1], dtype=np.int64),
            p_y20=np.array([0.5], dtype=np.float32),
        )
        self.gen = {"pairs": [], "items": []}

    def unit_inputs(self, uids):
        n = len(uids)
        return torch.zeros(n, dtype=torch.float32), torch.zeros(n, dtype=torch.float32)

    def gen_tensors(self, its):
        vals = torch.tensor([float(it["score"]) for it in its], dtype=torch.float32)
        is_g = torch.tensor([1.0 if it["is_garbled"] else 0.0 for it in its], dtype=torch.float32)
        return vals, is_g


def _make_args(m=0.2, garble_w=0.05, hard_boost=4.0):
    return argparse.Namespace(
        name="TEST",
        real_k=0,
        gen_k=0,
        text="none",
        tie_w=0.0,
        tie_batch=4,
        tie_target=0.5,
        pc_dirs="",
        tie_dirs="",
        g_lr=0.0,
        g_wd=None,
        fit_scope="train",
        gen_date_filter=False,
        t_clip=False,
        epochs=1,
        batch=4,
        lr=0.0,
        wd=0.0,
        dropout=0.0,
        m=m,
        distill_w=0.0,
        area_w=0.0,
        area_belt=0.3,
        garble_w=garble_w,
        garble_batch=4,
        area_batch=4,
        hard_boost=hard_boost,
        gen_dirs="stub",
        anchor_exp="stub_exp",
        anchor_name="V2",
    )


def _run_single_step(clean_scores, garbled_scores, s0=2.0, m=0.2, garble_w=0.05, hard_boost=4.0):
    """Execute `train_ctr_rm_v3_2.run_one` for 1 epoch with stubbed scores and return loss, grad, and diag G/s0."""
    pairs = [
        (
            {"variant": "clean_light", "score": float(sc), "is_garbled": False},
            {"variant": "garbled_light", "score": float(sg), "is_garbled": True},
        )
        for sc, sg in zip(clean_scores, garbled_scores)
    ]
    pools = {
        "garble": {"pairs": pairs, "strat": [("light", "stub")] * len(pairs)},
        "area": {"pairs": [], "strat": []},
    }
    strata = [("light", "stub")]
    data = _StubData()
    args = _make_args(m=m, garble_w=garble_w, hard_boost=hard_boost)

    captured_garble_losses = []
    created_models = []

    class _SpyF:
        @staticmethod
        def binary_cross_entropy_with_logits(*a, **kw):
            return F.binary_cross_entropy_with_logits(*a, **kw)

        @staticmethod
        def relu(x):
            out = F.relu(x)
            captured_garble_losses.append(float(garble_w * (out ** 2).mean().detach()))
            return out

    def _make_model(*a, **kw):
        mod = _StubScorer()
        created_models.append(mod)
        return mod

    real_stub = (
        np.zeros((1, 768), dtype=np.float32),
        np.zeros((1, 3), dtype=np.float32),
        np.zeros(768, dtype=np.float32),
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        with (
            mock.patch.object(T32, "F", _SpyF),
            mock.patch.object(T32, "anchor_ckpt", return_value="stub_best.pt"),
            mock.patch.object(T32, "load_net", return_value=(_StubScorer(), {})),
            mock.patch.object(
                T32.V3,
                "split_sets",
                return_value=(np.array([0], np.int64), np.array([0], np.int64), np.array([1], np.int64)),
            ),
            mock.patch.object(
                T32.V3, "gen_train_mask", side_effect=lambda _d, _sp, ps, _df=False: np.ones(len(ps), bool)
            ),
            mock.patch.object(T32.V3, "CTRRewardModelV3", side_effect=_make_model),
            mock.patch.object(T32.V3, "split_real", return_value=real_stub),
            mock.patch.object(T32.V3, "fit_projection", return_value=np.zeros((0, 768), dtype=np.float32)),
            mock.patch.object(T32.V3.v2, "epoch_items", return_value=np.array([0], np.int64)),
        ):
            # BoolTensor.mean() in the margins diagnostic is fixed (ctr_rm_v3_2 margins block),
            # so run_one must now complete end-to-end.
            T32.run_one(args, data, pools, strata, "f0", 42, tmpdir, s0)

        margins_path = os.path.join(tmpdir, "margins.json")
        margins_doc = json.load(open(margins_path)) if os.path.isfile(margins_path) else None

    assert len(captured_garble_losses) == 1, f"expected 1 garble loss step, got {captured_garble_losses}"
    model = created_models[0]
    grad = float(model.g_shift.grad.item()) if model.g_shift.grad is not None else 0.0
    # Last two eval calls are `model.score(*A)` then `model.score(*B)` from the end-of-training margins block.
    eval_calls = [c for c in model.score_calls if not c[0]]
    _, a_vals, a_is_g = eval_calls[-2]
    _, b_vals, b_is_g = eval_calls[-1]
    diag_lg_sd = ((a_vals - b_vals) / s0).numpy()
    return captured_garble_losses[0], grad, diag_lg_sd, (a_is_g.numpy(), b_is_g.numpy()), margins_doc


class TestCtrRmV32GarbleSign(unittest.TestCase):
    def test_hard_weights_boosts_only_margin_violators(self):
        """hard_weights() boosts only pairs with G = s(garbled) - s(clean) > -m * sigma0."""
        s0, m, boost = 2.0, 0.25, 4.0  # margin threshold: G <= -0.5 (i.e. G/s0 <= -0.25), exact in float32
        # Pairs with G = [-1.0, -0.5, -0.25, 0.0, +0.5] -> G/s0 = [-0.5, -0.25, -0.125, 0.0, +0.25]
        clean = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
        garbled = torch.tensor([0.0, 0.5, 0.75, 1.0, 1.5], dtype=torch.float32)
        GC = (clean, torch.zeros_like(clean))
        GG = (garbled, torch.ones_like(garbled))
        model = _StubScorer()
        allowed = np.arange(len(clean), dtype=np.int64)

        weights, gvals = m32.hard_weights(model, GC, GG, allowed, s0, m, boost, torch.device("cpu"), bs=2)

        expected_gvals = np.array([-0.5, -0.25, -0.125, 0.0, 0.25], dtype=np.float64)
        expected_weights = np.array([1.0, 1.0, 1.0 + boost, 1.0 + boost, 1.0 + boost], dtype=np.float64)
        np.testing.assert_allclose(gvals, expected_gvals, atol=1e-6)
        np.testing.assert_allclose(weights, expected_weights, atol=1e-6)
        # Boosted-to-unboosted weight ratio matches 1 + boost
        self.assertAlmostEqual(weights[2] / weights[0], 1.0 + boost, places=6)
        self.assertAlmostEqual(weights[4] / weights[1], 1.0 + boost, places=6)

    def test_garble_loss_zero_when_within_margin(self):
        """When s(garbled) <= s(clean) - m * sigma0, garble loss == 0 and gradient == 0."""
        s0, m, w = 2.0, 0.25, 0.05  # -m * s0 = -0.5 (exact in float32)
        # Strictly inside safe region (G = -1.0) and exact boundary (G = -0.5)
        for g_val in (-1.0, -0.5):
            loss, grad, diag_lg_sd, (a_is_g, b_is_g), _ = _run_single_step(
                [1.0, 1.0], [1.0 + g_val, 1.0 + g_val], s0=s0, m=m, garble_w=w
            )
            self.assertEqual(loss, 0.0, f"Expected zero loss for G={g_val}")
            self.assertEqual(grad, 0.0, f"Expected zero grad for G={g_val}")
            np.testing.assert_allclose(a_is_g, np.ones(2), atol=1e-6)
            np.testing.assert_allclose(b_is_g, np.zeros(2), atol=1e-6)
            np.testing.assert_allclose(diag_lg_sd, np.full(2, g_val / s0), atol=1e-6)

    def test_garble_loss_positive_and_monotonic_above_margin(self):
        """When s(garbled) > s(clean) - m * sigma0, loss > 0, strictly increases with G, and grad pushes G down."""
        s0, m, w = 2.0, 0.25, 0.05  # -m * s0 = -0.5 (exact in float32)
        g_values = [-0.25, 0.0, 0.5, 1.0]  # all > -0.5
        losses = []
        for g_val in g_values:
            loss, grad, diag_lg_sd, (a_is_g, b_is_g), _ = _run_single_step(
                [1.0, 1.0], [1.0 + g_val, 1.0 + g_val], s0=s0, m=m, garble_w=w
            )
            expected_loss = w * (g_val / s0 + m) ** 2
            self.assertGreater(loss, 0.0, f"Expected positive loss for G={g_val}")
            self.assertAlmostEqual(loss, expected_loss, places=6)
            # Positive d(loss)/d(s_garbled) ensures gradient descent lowers s(garbled), reducing G
            self.assertGreater(grad, 0.0, f"Expected positive grad wrt s(garbled) for G={g_val}")
            np.testing.assert_allclose(a_is_g, np.ones(2), atol=1e-6)
            np.testing.assert_allclose(b_is_g, np.zeros(2), atol=1e-6)
            np.testing.assert_allclose(diag_lg_sd, np.full(2, g_val / s0), atol=1e-6)
            losses.append(loss)

        for prev, nxt in zip(losses, losses[1:]):
            self.assertLess(prev, nxt, f"Expected strictly increasing loss with G, got {losses}")


if __name__ == "__main__":
    unittest.main()
