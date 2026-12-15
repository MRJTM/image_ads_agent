#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CTR RM v5 定稿结构的**硬常量**守卫（`code/reward/ctr/config/ctr_rm_v5_final.yaml`）。

定稿口径（which 改动都要先改变这里，才能改变线上结构）：
  - 三个融合开关全关：modality_dropout = 0 / plan_xattn = False / gate = False；
  - 文本塔锁 CLIP（SigLIP 文本 3-seed 全负，见 shared_context/code_dev/20261214_122945_sigtext_unify.md）；
  - text = A+B、ocr = off、visual = siglip384 / dual、seeds [42,43,44]、steps 9200；
  - 可训参数 **4,566,628**（id_emb 2,347,924 / tok_emb 0），fused_dim **768** =
      struct_proj 128 + vision 256 + title 128 + plan_sent 128 + plan_tok 128；
  - `--device` 默认 `cuda`，无 CUDA 必须报错，**不许静默回落 CPU**。

这些数取自真实 run（`tmp/code_dev/20261214_sigtext/ctrl_clip_AB/settings.json` 的 `structure.summary`），
本测试只读 cfg / structure_table，不构建 V5Data、不读任何特征。

跑法：python3 code/reward/ctr/tests/run_v5_tests.py FinalFreeze
      或 .venv/bin/python code/reward/ctr/tests/test_v5_final_freeze.py -v
"""
import argparse
import os
import sys
import unittest
import unittest.mock

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.data import dataset_v5 as DS  # noqa: E402
from code.reward.ctr.train import train_ctr_rm_v5 as TV  # noqa: E402
from code.tools import train_config as TC  # noqa: E402

FINAL_YAML = os.path.join(_REPO_ROOT, "code/reward/ctr/config/ctr_rm_v5_final.yaml")
FORMAL_YAML = os.path.join(_REPO_ROOT, "code/reward/ctr/config/ctr_rm_v5_both_formal.yaml")

# 定稿常量（不许从别的量算出来再断言）
N_PARAMS_FINAL = 4566628
N_PARAMS_ID_EMB = 2347924
N_PARAMS_TOK_EMB = 0
FUSED_DIM = 768
BRANCH_OUT = {"struct_proj": 128, "vision": 256, "title": 128, "plan_sent": 128, "plan_tok": 128}

# 真实 train pair 引用到的 id 基数 / 维数（来自同上 run 的 settings.json data 段）
ID_CARDS = {"advertiser_id": 5783, "campaign_id": 10516, "creative_id": 73461, "aweme": 56810, "country": 53,
            "ad_type": 1, "adgroup_optimize_goal": 9, "adgroup_text_language": 1, "inventory_type": 2,
            "is_smb_advertiser": 2, "l1_vertical_tag": 2, "l2_vertical_tag": 15, "l3_vertical_tag": 52,
            "l4_vertical_tag": 156}
ID_DIMS = {"advertiser_id": 16, "campaign_id": 16, "creative_id": 16, "aweme": 16, "country": 7, "ad_type": 1,
           "adgroup_optimize_goal": 3, "adgroup_text_language": 1, "inventory_type": 1, "is_smb_advertiser": 1,
           "l1_vertical_tag": 1, "l2_vertical_tag": 4, "l3_vertical_tag": 7, "l4_vertical_tag": 12}

SWITCH_KEYS = ("modality_dropout", "plan_xattn", "gate", "text_encoder")


def final_args():
    """按 `train_ctr_rm_v5.main` 的口径把 final.yaml 灌进 parser，返回解析后的 args（不碰数据/不碰 GPU）。"""
    ap = TV.build_parser()
    sub = []
    for act in ap._actions:
        if isinstance(act, argparse._SubParsersAction):
            sub.extend(act.choices.values())
    cfg = TC.load_train_config(FINAL_YAML)
    TC.apply_config(cfg, ap, *sub, source=FINAL_YAML, argv=[])      # argv=[]：不让 unittest 的 -k 干扰
    return ap.parse_args(["train"]), cfg


def cfg_of(a):
    """args → V5Config（与 `cmd_struct` / `V5Data.config` 同一组字段，不读任何特征文件）。"""
    td = DS.TEXT_ENCODER_DIMS[a.text_encoder]
    return DS.V5Config(inputs="both", text=a.text, ocr=(a.ocr == "on"), dropout=a.dropout,
                       tok_in_dim=4096, tok_dim=256, id_fields=DS.ID_FIELDS, id_cards=ID_CARDS, id_dims=ID_DIMS,
                       vision_encoder=a.vision_encoder, vision_mode=a.vision_mode,
                       vision_dim=DS.VISION_DIMS[a.vision_encoder],
                       plan_dim=td["plan"], ocr_dim=td["ocr"], title_dim=td["title"],
                       text_encoder=a.text_encoder, modality_dropout=a.modality_dropout,
                       plan_xattn=a.plan_xattn, gate=a.gate)


class TestV5FinalFreeze(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.raw = final_args()
        cls.rows, cls.summ = DS.structure_table(cfg_of(cls.a))
        cls.by = {r["branch"]: r for r in cls.rows}

    # ------------------------------------------------------------ yaml 口径
    def test_yaml_switches_off(self):
        self.assertEqual(self.a.modality_dropout, 0.0)
        self.assertIs(self.a.plan_xattn, False)
        self.assertIs(self.a.gate, False)

    def test_yaml_text_side_locked_to_clip(self):
        self.assertEqual(self.a.text, "A+B")
        self.assertEqual(self.a.ocr, "off")
        self.assertEqual(self.a.text_encoder, "clip")
        self.assertEqual((self.a.vision_encoder, self.a.vision_mode), ("siglip384", "dual"))

    def test_yaml_train_protocol(self):
        self.assertEqual(list(self.a.seeds), [42, 43, 44])
        self.assertEqual((self.a.steps, self.a.batch, self.a.eval_every), (9200, 128, 200))
        self.assertEqual(self.a.device, "cuda")                     # 默认就要求 GPU

    def test_yaml_superset_of_formal(self):
        """除 `out` 与四个新增键外，final 的超参必须与 both_formal 逐键相同（防止悄悄改超参）。"""
        formal = TC.flatten_config(TC.load_train_config(FORMAL_YAML))
        final = TC.flatten_config(self.raw)
        for k, v in formal.items():
            if k == "out":
                continue
            self.assertIn(k, final)
            self.assertEqual(final[k], v, k)
        self.assertEqual(set(final) - set(formal), set(SWITCH_KEYS))

    # ------------------------------------------------------------ 结构 / 参数
    def test_n_params_hardcoded(self):
        self.assertEqual(self.summ["n_params_trainable"], N_PARAMS_FINAL)
        self.assertEqual(self.summ["n_params_id_emb"], N_PARAMS_ID_EMB)
        self.assertEqual(self.summ["n_params_tok_emb"], N_PARAMS_TOK_EMB)

    def test_fused_dim_decomposition(self):
        self.assertEqual(self.summ["fused_dim"], FUSED_DIM)
        got = {b: self.by[b]["out"] for b in BRANCH_OUT}
        self.assertEqual(got, BRANCH_OUT)
        self.assertEqual(sum(got.values()), FUSED_DIM)               # 5 路 = 128+256+128+128+128

    def test_branch_widths_clip(self):
        """文本三路仍是 CLIP 宽度：plan_sent 512、title 768、没有 OCR 分支。"""
        self.assertEqual(self.by["title"]["in"], 768)
        self.assertEqual(self.by["plan_sent"]["in"], 512)
        self.assertNotIn("ocr_sent", self.by)
        self.assertEqual(self.by["plan_tok"]["in"], 4096)            # 路径 C/B 的 token 输入宽
        self.assertEqual(self.by["plan_tok"]["out"], 128)
        self.assertEqual(self.by["vision"]["in"], 1152)

    def test_switch_branches_absent(self):
        """三开关全关时不许出现任何新分支 / 新参数（全关 = 现役 concat 融合）。"""
        names = {r["name"] for r in self.rows}
        for bad in ("gate_logit", "xattn", "plan_xattn", "modality_gate"):
            self.assertNotIn(bad, names)

    # ------------------------------------------------------------ 设备：不许静默回落 CPU
    def test_device_no_cpu_fallback(self):
        import torch  # 只在设备用例里导入
        for dev in ("cuda", "auto"):
            with unittest.mock.patch.object(torch.cuda, "is_available", return_value=False):
                with self.assertRaisesRegex(RuntimeError, "CUDA"):
                    TV.pick_device(self.a if dev == "cuda" else TV.build_parser().parse_args(["train", "--device", "auto"]))
        with unittest.mock.patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "--allow-cpu"):
                TV.pick_device(TV.build_parser().parse_args(["train", "--device", "cpu"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)