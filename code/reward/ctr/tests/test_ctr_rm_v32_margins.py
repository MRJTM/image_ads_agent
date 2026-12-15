"""CPU unit tests for the CTR RM v3.2 end-of-training margins diagnostic.

Regression for two crashes that only showed up on a real (fold) split:

1. ``lg`` was scored over the *full* pair pool (length N_all) while ``lv`` was built
   from ``allowed[kind]`` (length N_allowed).  Any split whose allowed set is a
   proper subset -- every real fold -- raised ``IndexError`` at ``lg[selm]``.
   The fix restricts ``lg`` to the allowed indices first.
2. ``(lg > -m).mean()`` on a BoolTensor raises ``RuntimeError`` on torch 2.6
   ("could not infer output dtype"); the fix is ``.float().mean()``.

The test drives ``train_ctr_rm_v3_2.run_one`` with a stub scorer and a stub dataset
(following ``test_ctr_rm_v32_garble.py``) and masks two of four garble pairs so
that ``allowed`` is a proper subset of the pool.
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

from code.reward.ctr.train import train_ctr_rm_v3_2 as T32


class _StubScorer(nn.Module):
    """Minimal scorer: ``vals + is_garbled * g_shift`` (g_shift is a no-op parameter)."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.zeros(768))
        self.U = None
        self.g_shift = nn.Parameter(torch.tensor(0.0))

    def score(self, vals, is_garbled):
        return vals + is_garbled * self.g_shift


class _StubData:
    """Minimal data container compatible with ``train_ctr_rm_v3_2.run_one`` on CPU."""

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


def _make_args(m=0.25, s0_default=0.0):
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
        garble_w=0.05,
        garble_batch=4,
        area_batch=4,
        hard_boost=4.0,
        gen_dirs="stub",
        anchor_exp="stub_exp",
        anchor_name="V2",
    )


class TestCtrRmV32MarginsDiagnostic(unittest.TestCase):
    def test_margins_allowed_subset_no_crash_and_values(self):
        """allowed ⊊ full pool: margins diagnostic runs, subsets lg, and reports float values."""
        s0, m = 2.0, 0.25  # -m * s0 = -0.5 in raw score units
        # Four garble pairs; variants: light, heavy, light, heavy.  Pair 0 and 2 are masked out.
        specs = [
            # (clean_score, garbled_score, level)
            (1.0, 0.0, "light"),   # G = -1.0  (masked)
            (1.0, 1.5, "heavy"),   # G = +0.5  (allowed)
            (1.0, 0.9, "light"),   # G = -0.1  (masked)
            (1.0, 0.4, "heavy"),   # G = -0.6  (allowed)
        ]
        pairs = [
            ({"variant": f"clean_{lv}", "score": float(c), "is_garbled": False},
             {"variant": f"garbled_{lv}", "score": float(g), "is_garbled": True})
            for c, g, lv in specs
        ]
        # strata_names sorts (level, tag) tuples; both levels x one tag.
        strat = [(lv, "stub") for _, _, lv in specs]
        pools = {"garble": {"pairs": pairs, "strat": strat}, "area": {"pairs": [], "strat": []}}
        strata = [("heavy", "stub"), ("light", "stub")]
        data = _StubData()
        args = _make_args(m=m)

        def _train_mask(_d, _split, ps, _df=False):
            # The real split mask keeps only pairs 1 and 3 of the garble pool -> allowed ⊊ all.
            if len(ps) == len(pairs):
                return np.array([False, True, False, True], bool)
            return np.ones(len(ps), bool)

        real_stub = (
            np.zeros((1, 768), dtype=np.float32),
            np.zeros((1, 3), dtype=np.float32),
            np.zeros(768, dtype=np.float32),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                mock.patch.object(T32, "anchor_ckpt", return_value="stub_best.pt"),
                mock.patch.object(T32, "load_net", return_value=(_StubScorer(), {})),
                mock.patch.object(
                    T32.V3, "split_sets",
                    return_value=(np.array([0], np.int64), np.array([0], np.int64), np.array([1], np.int64)),
                ),
                mock.patch.object(T32.V3, "gen_train_mask", side_effect=_train_mask),
                mock.patch.object(T32.V3, "CTRRewardModelV3", side_effect=lambda *a, **k: _StubScorer()),
                mock.patch.object(T32.V3, "split_real", return_value=real_stub),
                mock.patch.object(T32.V3, "fit_projection", return_value=np.zeros((0, 768), dtype=np.float32)),
                mock.patch.object(T32.V3.v2, "epoch_items", return_value=np.array([0], np.int64)),
            ):
                # Must not raise IndexError (lg/lv length mismatch) nor RuntimeError (BoolTensor.mean).
                done = T32.run_one(args, data, pools, strata, "f0", 42, tmpdir, s0)

            self.assertEqual(done["steps"], 1)
            settings = json.load(open(os.path.join(tmpdir, "settings.json")))
            margins = json.load(open(os.path.join(tmpdir, "margins.json")))["margins"]

        # n_garble_pairs records the allowed subset, not the full pool.
        self.assertEqual(settings["n_garble_pairs"], 2)
        # allowed only holds heavy pairs -> no light key, heavy mean of G/s0 over [0.5, -0.6].
        self.assertNotIn("garble_light_sd", margins)
        self.assertAlmostEqual(margins["garble_heavy_sd"], (0.5 + -0.6) / s0 / 2, places=4)
        # one of the two allowed pairs (G=+0.5) violates the -m*s0 margin.
        self.assertIsInstance(margins["garble_frac_violating"], float)
        self.assertAlmostEqual(margins["garble_frac_violating"], 0.5, places=6)


if __name__ == "__main__":
    unittest.main()