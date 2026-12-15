"""Unit tests for relevance_rm_trainer gradient accumulation with None batches."""

import os
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn

from code.reward.relevance.trainer import relevance_rm_trainer as tr


class _DummyDataset(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class TestRelevanceTrainerGradAccum(unittest.TestCase):
    def _run_with_items(self, items, grad_accum=2):
        with tempfile.TemporaryDirectory() as tmpdir:
            model = nn.Linear(2, 1)
            fusion = nn.Identity()
            log_tau = nn.Parameter(torch.tensor(0.0))
            opt = torch.optim.SGD([*model.parameters(), log_tau], lr=0.1)

            step_calls = []
            orig_step = opt.step

            def counting_step(*args, **kwargs):
                step_calls.append(1)
                return orig_step(*args, **kwargs)

            opt.step = counting_step

            args = tr.TrainingArguments(
                output_dir=tmpdir,
                per_device_train_batch_size=1,
                num_train_epochs=1,
                gradient_accumulation_steps=grad_accum,
                dataloader_num_workers=0,
                logging_steps=0,
                device="cpu",
                bf16=False,
            )

            def fake_collate(batch):
                return batch[0]

            def fake_forward(m, proc, batch, device, tau, fus):
                out = m(batch["x"]).squeeze(-1)
                return out, torch.sigmoid(out / tau), {}

            def fake_loss(score, max_cos, batch, a, aux=None):
                loss = (score - 0.5).pow(2).mean()
                z = loss.detach()
                return loss, z, z, z, z

            trainer = tr.Trainer(
                model=model,
                args=args,
                train_dataset=_DummyDataset(items),
                eval_dataset=_DummyDataset([]),
                data_collator=fake_collate,
                compute_loss=fake_loss,
                optimizer=opt,
                fusion=fusion,
                log_tau=log_tau,
            )
            fake_metrics = {
                "accuracy": 0.5,
                "macro_f1": 0.5,
                "pairwise": {"overall_accuracy": 0.5, "matrix": [], "counts": []},
                "thresholds": [0.1, 0.2, 0.3],
            }
            with patch.object(tr, "forward_scores", side_effect=fake_forward), \
                 patch.object(trainer, "evaluate", return_value=fake_metrics), \
                 patch.object(trainer, "save_model"):
                trainer._last_rows = []
                trainer.train()

            return len(step_calls), trainer.state["global_step"]

    def test_empty_batches_do_not_break_grad_accum(self):
        valid = {"x": torch.tensor([[1.0, 2.0]])}
        steps_clean, g_clean = self._run_with_items([valid, valid, valid, valid], grad_accum=2)
        steps_with_none, g_none = self._run_with_items(
            [valid, None, valid, None, valid, valid], grad_accum=2
        )
        self.assertEqual(steps_clean, 2)
        self.assertEqual(steps_with_none, steps_clean)
        self.assertEqual(g_none, g_clean)

    def test_tail_flush_with_empty_batches(self):
        valid = {"x": torch.tensor([[1.0, 2.0]])}
        steps_tail, g_tail = self._run_with_items([valid, None, valid, valid, None], grad_accum=2)
        self.assertEqual(steps_tail, 2)
        self.assertEqual(g_tail, 3)


if __name__ == "__main__":
    unittest.main()
