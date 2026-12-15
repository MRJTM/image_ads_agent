#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""断点续训单测（CPU + v5_synth 合成数据，不读共享盘大数据、不写 tmp/output）。

核心验收（本文件 `test_resume_bitwise_200_steps`）：
  (a) 一气跑完 200 步；
  (b) 在第 100 步「模拟被杀」——训练循环停下、丢掉模型/优化器/采样流对象，
      磁盘上只把 `trainer_state.pt` 当作恢复输入；再用 `trainer_state.pt` 续到 200 步。
  断言：两次最终 `state_dict` **逐位相等**、val `inter_auc` 精确相等、
        `train_log.jsonl` 的 step 序列恰好是 `1..200`（连续且无重复）。

其余用例：
  - `test_mismatch_and_corruption_are_refused`：指纹不一致 / 文件损坏时 strict 抛错、
    `resume_auto=True` 明确打印理由后从头开始（绝不静默续训）；
  - `test_resolve_resume_modes`：`auto` / 显式路径 / `--redo` / 未指定 的解析语义。

跑法：`python3 code/reward/ctr/tests/run_v5_tests.py Resume`
      `python3 -m unittest code.reward.ctr.tests.test_v5_resume -v`
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
os.environ.setdefault("OMP_NUM_THREADS", "4")

from code.reward.ctr.data import dataset_v5 as DS  # noqa: E402
from code.reward.ctr.tests import v5_synth as SY  # noqa: E402
from code.reward.ctr.train import train_ctr_rm_v5 as TV  # noqa: E402
from code.reward.ctr.trainer import ctr_rm_trainer as TR  # noqa: E402

torch = None
M = None

STEPS = 200
CUT = 100
BATCH = 16
SEED = 42
# 故意不用 1e-2：合成数据可分，1e-2 在 ~70 步就把 loss 压到 0、梯度精确为 0，
# 之后「续训是否真的恢复了 RNG/采样流」在最终权重上体现不出来（测试会变空）。
# 3e-3 让 100→200 步仍有非零梯度，逐位断言才有鉴别力。
LR = 3e-3


def read_jsonl(path):
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


class _StopAt(TR.TrainerCallback):
    """到达指定全局步后置 `should_training_stop`：模拟「进程被杀」时训练循环不再往前走。

    `Trainer.train()` 在 `on_step_end` 之后还会执行该步的日志 / 评测 / `save_state`，
    因此停下时 `trainer_state.pt` 已完整落盘，与真实 kill 后磁盘上的状态一致。
    """

    def __init__(self, step):
        self.step = int(step)

    def on_step_end(self, args, state, control, **kwargs):
        if int(state.get("global_step", 0)) >= self.step:
            control.should_training_stop = True


class _KillAt(TR.TrainerCallback):
    """在指定步直接抛异常，模拟「进程被 kill」：连该步的日志/评测都不会写。

    用于验证最坏情况——磁盘上的 `trainer_state.pt` 落后于日志（state 在 25 步，
    日志已写到 49 步），续训必须把 26..49 这些未提交的行回滚掉，否则会重复。
    """

    def __init__(self, step):
        self.step = int(step)

    def on_step_end(self, args, state, control, **kwargs):
        if int(state.get("global_step", 0)) >= self.step:
            raise RuntimeError(f"simulated kill at step {self.step}")


class ResumeBase(SY.SynthBase):
    n_camp = 20
    D = None

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        global torch, M
        torch = DS._torch()
        torch.set_num_threads(4)
        from code.reward.ctr.model import ctr_rm_v5 as _m
        M = _m
        cls.D = SY.make_data(cls.S, "both", "A+B").to("cpu")

    def setUp(self):
        torch.manual_seed(0)
        self.logs = []

    # ------------------------------------------------------------------ 构造
    def make_trainer(self, out_dir, steps=STEPS, state_every=CUT, stop_at=None, kill_at=None, eval_steps=CUT):
        """按训练入口的接线方式构造一个 Trainer（同 seed / 同数据 / 同采样流）。"""
        os.makedirs(out_dir, exist_ok=True)
        D = self.D
        dev = D.dev
        T = D.pairs["train"]
        tr_use = D.ctr20_idx("train", "both")
        import random
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        model = M.CTRRewardModelV5(D.cfg, tok_table=D.tok_table).to(dev)
        opt = torch.optim.AdamW(model.trainable_parameters(), lr=LR, weight_decay=0.0)
        rng = np.random.default_rng(SEED)
        stream = DS.PairStream({DS.INTER: tr_use[T.ptype[tr_use] == DS.INTER],
                                DS.CROSS: tr_use[T.ptype[tr_use] == DS.CROSS]},
                               BATCH, "both", rng)
        w_np, _ = DS.isq_weights(T, tr_use, 0.5)
        w_all = np.zeros(len(T), np.float32)
        w_all[tr_use] = w_np
        td = {"D": D, "stream": stream,
              "t_ua": torch.from_numpy(T.ua).to(dev), "t_ub": torch.from_numpy(T.ub).to(dev),
              "t_y": torch.from_numpy(T.y == 1).to(dev), "t_w": torch.from_numpy(w_all).to(dev)}
        hp = TV.HP(batch=BATCH, lr=LR, wd=0.0, steps=steps, warmup=0.05,
                   eval_every=eval_steps, log_every=1, train_eval_pairs=0)
        args = TR.TrainingArguments(
            output_dir=out_dir, per_device_train_batch_size=BATCH, learning_rate=LR, weight_decay=0.0,
            num_train_steps=steps, warmup=0.05, logging_steps=1, eval_steps=eval_steps, save_steps=eval_steps,
            seed=SEED, max_grad_norm=5.0, score_bs=64, state_every=state_every)
        cbs = ([_StopAt(stop_at)] if stop_at else []) + ([_KillAt(kill_at)] if kill_at else [])
        trainer = TR.Trainer(
            model=model, args=args, train_dataset=td, compute_loss=M.pairwise_bce, optimizer=opt,
            log_fn=self.logs.append, val_fn=TV.make_val_fn(D, 64), train_fn=TV.make_train_fn(D, hp),
            n_train_pairs=len(tr_use), metrics4=TV.METRICS4,
            callbacks=(cbs or None))
        return trainer, model

    @staticmethod
    def state_dict_cpu(model):
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


# ====================================================================== 核心
class TestResumeBitwise(ResumeBase, unittest.TestCase):

    def test_resume_bitwise_200_steps(self):
        """(a) 200 步一气跑完 vs (b) 100 步被杀后 resume 到 200：最终权重 / val 指标 / 日志逐位一致。"""
        out_a = os.path.join(self.tmp, "a")
        out_b = os.path.join(self.tmp, "b")

        # ---- (a) 不中断
        tr_a, model_a = self.make_trainer(out_a)
        res_a = tr_a.train()
        state_a = self.state_dict_cpu(model_a)
        del tr_a, model_a
        gc.collect()

        # ---- (b) 第 100 步模拟被杀：对象全部丢掉，只留磁盘上的 trainer_state.pt
        tr_b1, model_b1 = self.make_trainer(out_b, stop_at=CUT)
        tr_b1.train()
        state_path = os.path.join(out_b, "trainer_state.pt")
        self.assertTrue(os.path.isfile(state_path), "第 100 步必须已经落盘 trainer_state.pt")
        payload = torch.load(state_path, map_location="cpu", weights_only=False)
        self.assertEqual(payload["format"], TR.STATE_FORMAT)
        self.assertEqual(int(payload["state"]["global_step"]), CUT)
        # ckpt.pt / done.json 不是续训输入：删掉也能续（真实 kill 时它们可能根本不存在）
        for stale in ("ckpt.pt", "done.json"):
            p = os.path.join(out_b, stale)
            if os.path.isfile(p):
                os.remove(p)
        del tr_b1, model_b1
        gc.collect()

        # ---- (b) 新进程/新对象：只靠 trainer_state.pt 续到 200
        tr_b2, model_b2 = self.make_trainer(out_b)
        res_b = tr_b2.train(resume_from_checkpoint=state_path)
        state_b = self.state_dict_cpu(model_b2)

        # 1) 最终 state_dict 逐位相等
        self.assertEqual(sorted(state_a), sorted(state_b), "state_dict 键集合不一致")
        for k in state_a:
            self.assertEqual(tuple(state_a[k].shape), tuple(state_b[k].shape), k)
            self.assertTrue(torch.equal(state_a[k], state_b[k]), f"张量 {k} 续训后与不中断不逐位相等")

        # 2) val inter_auc 精确相等（同一 step 的同一个浮点值）
        va = read_jsonl(os.path.join(out_a, "val_log.jsonl"))
        vb = read_jsonl(os.path.join(out_b, "val_log.jsonl"))
        self.assertTrue(va and vb, "val_log.jsonl 不应为空")
        self.assertEqual(va[-1]["step"], STEPS)
        self.assertEqual(vb[-1]["step"], STEPS)
        self.assertIsNotNone(va[-1].get("inter_auc"))
        self.assertEqual(va[-1]["inter_auc"], vb[-1]["inter_auc"])
        self.assertEqual(res_a["best_step"], res_b["best_step"])
        self.assertEqual(res_a["best_val_inter_auc"], res_b["best_val_inter_auc"])

        print(f"[bitwise] tensors={len(state_a)} best_step={res_a['best_step']} "
              f"best_val={res_a['best_val_inter_auc']!r} step200_inter_auc={va[-1]['inter_auc']!r} "
              f"train_log=1..{STEPS}")

        # 3) train_log 的 step 连续 1..200、无重复、无缺口
        sa = [r["step"] for r in read_jsonl(os.path.join(out_a, "train_log.jsonl"))]
        sb = [r["step"] for r in read_jsonl(os.path.join(out_b, "train_log.jsonl"))]
        self.assertEqual(sa, list(range(1, STEPS + 1)))
        self.assertEqual(sb, list(range(1, STEPS + 1)))
        self.assertEqual(len(sb), len(set(sb)))
        # val_log 也没有重复（只在 100 / 200 各一次）
        self.assertEqual([r["step"] for r in vb], [CUT, STEPS])

    def test_resume_mid_interval_log_history(self):
        """最坏情况：state 落在 25 步，进程在 50 步被杀（日志已写到 49）——续训必须回滚 26..49 再补齐。"""
        out = os.path.join(self.tmp, "mid")
        tr1, m1 = self.make_trainer(out, steps=60, state_every=25, eval_steps=100, kill_at=50)
        with self.assertRaises(RuntimeError):
            tr1.train()
        del tr1, m1
        gc.collect()

        st = torch.load(os.path.join(out, "trainer_state.pt"), map_location="cpu", weights_only=False)
        self.assertEqual(int(st["state"]["global_step"]), 25, "最后提交的 state 应在 25 步")
        before = [r["step"] for r in read_jsonl(os.path.join(out, "train_log.jsonl"))]
        self.assertEqual(before, list(range(1, 50)), "被杀时日志应写到 49 步（超在 state 前面）")

        tr2, m2 = self.make_trainer(out, steps=60, state_every=25, eval_steps=100)
        tr2.train(resume_from_checkpoint=os.path.join(out, "trainer_state.pt"))
        steps = [r["step"] for r in read_jsonl(os.path.join(out, "train_log.jsonl"))]
        self.assertEqual(steps, list(range(1, 61)), "续训后 step 必须 1..60 连续且无重复")
        self.assertEqual(len(steps), len(set(steps)))
        del tr2, m2
        gc.collect()


# ====================================================================== 失败安全
class TestResumeFailureSafe(ResumeBase, unittest.TestCase):

    def _make_checkpoint(self, out, steps=20):
        tr, m = self.make_trainer(out, steps=steps, state_every=10, stop_at=steps)
        tr.train()
        del tr, m
        gc.collect()
        return os.path.join(out, "trainer_state.pt")

    def test_fingerprint_mismatch_strict_raises(self):
        out = os.path.join(self.tmp, "fp")
        path = self._make_checkpoint(out, steps=20)
        tr, m = self.make_trainer(out, steps=30, state_every=10)      # 总步数变了 → 指纹不一致
        with self.assertRaises(TR.ResumeMismatch) as ctx:
            tr.train(resume_from_checkpoint=path)
        self.assertIn("num_train_steps", str(ctx.exception))
        del tr, m
        gc.collect()

    def test_auto_ignores_mismatch_and_prints_reason(self):
        out = os.path.join(self.tmp, "auto_fp")
        path = self._make_checkpoint(out, steps=20)
        self.logs = []
        tr, m = self.make_trainer(out, steps=20, state_every=10)
        tr.args.num_train_steps = 20
        tr.args.warmup = 0.5                                          # 只改 warmup 也视为配置变化
        res = tr.train(resume_from_checkpoint=path, resume_auto=True)
        self.assertTrue(any("忽略" in s and "从头开始" in s for s in self.logs),
                        f"resume auto 必须打印忽略理由，实际日志：{self.logs[-3:]}")
        self.assertEqual(int(tr.state["global_step"]), 20)             # 从头跑完 20 步，而不是抛错
        del tr, m
        gc.collect()

    def test_corrupted_state_is_refused(self):
        out = os.path.join(self.tmp, "corrupt")
        path = self._make_checkpoint(out, steps=20)
        with open(path, "wb") as f:
            f.write(b"this is not a torch checkpoint")
        tr, m = self.make_trainer(out, steps=20, state_every=10)
        with self.assertRaises(Exception):
            tr.train(resume_from_checkpoint=path)
        del tr, m
        gc.collect()

        self.logs = []
        tr2, m2 = self.make_trainer(out, steps=20, state_every=10)
        tr2.train(resume_from_checkpoint=path, resume_auto=True)
        self.assertTrue(any("忽略" in s for s in self.logs))
        del tr2, m2
        gc.collect()


# ====================================================================== 解析
class TestResolveResume(unittest.TestCase):

    def test_resolve_modes(self):
        import tempfile
        d = tempfile.mkdtemp(prefix="resume_resolve_")
        try:
            p = os.path.join(d, "trainer_state.pt")
            with open(p, "wb"):
                pass
            self.assertEqual(TR.resolve_resume("", d), (None, ""))
            self.assertEqual(TR.resolve_resume("auto", d)[0], p)
            self.assertEqual(TR.resolve_resume("auto", d, redo=True)[0], None)
            self.assertEqual(TR.resolve_resume(p, d)[0], os.path.abspath(p))
            with self.assertRaises(FileNotFoundError):
                TR.resolve_resume(os.path.join(d, "missing.pt"), d)
            why = TR.resolve_resume("auto", os.path.join(d, "nope"))[1]
            self.assertIn("不存在", why)
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)