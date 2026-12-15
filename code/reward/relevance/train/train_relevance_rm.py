#!/usr/bin/env python3
"""CLIP-L/14 相关性奖励模型（Relevance RM）的唯一 CLI 训练入口。

核心作用：
  解析 YAML 训练配置与命令行覆盖参数，加载并划分 train / calib / val 三份 carousel group 数据，
  组装 ``CLIPModel + CarouselFusion + 可学习 log_tau``，构造 ``TrainingArguments`` 与 ``Trainer``
  并启动完整微调与评估选模流程。支持 ``full``（全量双塔微调）与 ``lora``（双塔 LoRA）两种模式。

输入：
  - YAML 配置（可选，``--config code/reward/relevance/config/relevance_rm_*.yaml``）与 CLI 覆盖参数。
  - 训练/验证 query 分桶与细粒度审计分 JSON（默认位于 ``tmp/benchmark/20261001_20261030_feed/feature/...``）、
    ``carousels.json`` 及本地图片缓存目录 ``tmp/cache/data/images/{carousel_id}/{i}.jpg``。
  - 本地离线 HuggingFace 缓存（脚本顶部强制设置 ``TRANSFORMERS_OFFLINE=1`` / ``HF_HUB_OFFLINE=1``）。

输出：
  - 在 ``<out-dir>/<run-name>/`` 下写出：``config_resolved.yaml``、``args.json``、``train_log.txt``、
    以及由 ``Trainer`` 生成的 ``best.pt``、``metrics.json``、``predictions.csv`` 与诊断 PNG 图表。

与其他模块的关系：
  - 被 ``code/reward/relevance/script/train_relevance_rm_*.sh`` 四个实验脚本直接调用，也被
    ``code/reward/relevance/tests/test_relevance_config.py`` 导入 ``build_parser`` 校验 YAML 键合法性。
  - 调用 ``code/tools/train_config.py`` 加载与合并 YAML 配置；
    调用 ``code/reward/relevance/data/dataset.py``（``build_groups``/``GroupDataset``/``collate``）准备数据；
    调用 ``code/reward/relevance/model/relevance_rm.py``（``build_model``）建模型；
    调用 ``code/reward/relevance/trainer/relevance_rm_trainer.py``（``Trainer``/``TrainingArguments``）执行训练。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys

os.environ.setdefault("HF_HOME", "/mnt/bn/genai-global-apply-ml/zhijie/hf_cache")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch

from code.reward.relevance.data.dataset import GroupDataset, build_groups, collate, load_json
from code.reward.relevance.model.relevance_rm import CLIP_NAME, build_model
from code.reward.relevance.trainer.relevance_rm_trainer import Trainer, TrainingArguments
from code.tools.train_config import (
    apply_config,
    find_config_path,
    load_train_config,
    resolved_config_yaml,
)

BASE = os.path.join(REPO_ROOT, "tmp/benchmark/20261001_20261030_feed")
DEFAULT_TRAIN = os.path.join(BASE, "feature/20261106_query_gen_gemini-3.6-flash+deepseek-flash/carousel_query_gen_train.json")
DEFAULT_TRAIN_SCORES = os.path.join(BASE, "feature/20261106_query_gen_gemini-3.6-flash+deepseek-flash/carousel_query_gen_train_scores.json")
DEFAULT_VAL = os.path.join(BASE, "feature/20261106_query_gen_gemini-3.6-flash+deepseek-flash/carousel_query_gen_res.json")
DEFAULT_VAL_SCORES = os.path.join(BASE, "feature/20261106_query_gen_gemini-3.6-flash+deepseek-flash/carousel_query_gen_scores.json")
DEFAULT_CARS = os.path.join(BASE, "base_data/carousels.json")
DEFAULT_IMAGES = os.path.join(REPO_ROOT, "tmp/cache/data/images")


def build_parser() -> argparse.ArgumentParser:
    """构建相关性 RM 训练 CLI 参数解析器。

    所有参数名与 ``code/reward/relevance/config/relevance_rm_*.yaml`` 的键一一对应
    （去掉 ``--`` 并将 ``-`` 转为 ``_``），命令行显式传入的参数优先级高于 YAML 配置。

    返回：
      argparse.ArgumentParser: 已注册全部数据、模型、损失与训练超参的解析器。
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="",
                    help="训练配置：code/reward/relevance/config/<模型名>_<配置名>.yaml；命令行上另给的参数覆盖它")
    ap.add_argument("--train-json", default=DEFAULT_TRAIN)
    ap.add_argument("--train-ids-file", default="",
                    help="optional JSON list of carousel ids to keep (e.g. URL-disjoint train subset)")
    ap.add_argument("--train-scores-json", default=DEFAULT_TRAIN_SCORES)
    ap.add_argument("--val-json", default=DEFAULT_VAL)
    ap.add_argument("--val-scores-json", default=DEFAULT_VAL_SCORES)
    ap.add_argument("--carousels-json", default=DEFAULT_CARS)
    ap.add_argument("--image-dir", default=DEFAULT_IMAGES)
    ap.add_argument("--out-dir", default="tmp/output/relevance_clip_ft")
    ap.add_argument("--run-name", default="run")
    ap.add_argument("--mode", choices=["full", "lora"], default="lora")
    ap.add_argument("--clip-name", default=CLIP_NAME)
    ap.add_argument("--fusion", choices=["max", "mean", "mlp", "attn"], default="max")
    ap.add_argument("--fusion-hidden", type=int, default=0)
    ap.add_argument("--fusion-dropout", type=float, default=0.1)
    ap.add_argument("--fusion-heads", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-groups", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--lambda-pair", type=float, default=0.5)
    ap.add_argument("--lambda-list", type=float, default=0.2)
    ap.add_argument("--lambda-hard", type=float, default=0.0,
                    help="weight for in-batch same-l2/different-campaign hard negatives")
    ap.add_argument("--hard-margin", type=float, default=0.05)
    ap.add_argument("--hard-pair-gamma", type=float, default=0.0,
                    help="focal exponent on misordered within-carousel pairs; 0 = off")
    ap.add_argument("--pair-margin", type=float, default=0.1)
    ap.add_argument("--pair-tau", type=float, default=0.1)
    ap.add_argument("--list-tau", type=float, default=0.15)
    ap.add_argument("--huber-delta", type=float, default=0.1)
    ap.add_argument("--tau-init", type=float, default=0.07)
    ap.add_argument("--max-images", type=int, default=4)
    ap.add_argument("--eval-max-images", type=int, default=8)
    ap.add_argument("--max-queries", type=int, default=20)
    ap.add_argument("--max-train-groups", type=int, default=0)
    ap.add_argument("--max-val-groups", type=int, default=0)
    ap.add_argument("--calib-ratio", type=float, default=0.05)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast on CUDA")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--select-metric", choices=["accuracy", "pairwise"], default="pairwise")
    ap.add_argument("--eval-baseline", action="store_true",
                    help="evaluate the frozen pretrained model on the same calib/val split before training")
    return ap


def main():
    """CLI 主入口：合并配置 -> 切分 train/calib/val -> 构建模型与 log_tau -> 启动 Trainer.train()。"""
    cfg_path = find_config_path()
    ap = build_parser()
    cfg = load_train_config(cfg_path) if cfg_path else {}
    apply_config(cfg, ap, source=cfg_path or "")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    run_dir = os.path.join(args.out_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    if cfg:
        with open(os.path.join(run_dir, "config_resolved.yaml"), "w", encoding="utf-8") as f:
            f.write(resolved_config_yaml(cfg, args, ap))
    log_path = os.path.join(run_dir, "train_log.txt")

    def log(s):
        print(s, flush=True)
        with open(log_path, "a") as f:
            f.write(s + "\n")

    log(f"[args] {json.dumps(vars(args), ensure_ascii=False)}")
    with open(os.path.join(run_dir, "args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    # 显式从训练集剔除 val_ids 防止数据泄漏；随后随机打乱并切出 calib_ratio（默认 5%）
    # 作为独立阈值校准集 calib_ds（只用于拟合 4 档分类阈值，不参与梯度更新）。
    val_ids = set(load_json(args.val_json).keys())
    train_ids = set(load_json(args.train_ids_file)) if args.train_ids_file else None
    train_groups = build_groups(args.train_json, args.train_scores_json, args.carousels_json,
                                args.image_dir, args.max_images, args.max_queries,
                                exclude_ids=val_ids, include_ids=train_ids, max_groups=0)
    val_groups = build_groups(args.val_json, args.val_scores_json, args.carousels_json,
                              args.image_dir, args.eval_max_images, args.max_queries,
                              max_groups=args.max_val_groups)
    if not train_groups or not val_groups:
        raise SystemExit(f"empty data: train={len(train_groups)} val={len(val_groups)}")
    random.shuffle(train_groups)
    if args.max_train_groups:
        train_groups = train_groups[:args.max_train_groups]
    n_calib = max(1, int(len(train_groups) * args.calib_ratio))
    calib_groups, train_groups = train_groups[:n_calib], train_groups[n_calib:]
    log(f"[data] train={len(train_groups)} calib={len(calib_groups)} val={len(val_groups)}")

    model, processor, fusion = build_model(
        args.mode, args.device, args.clip_name, args.lora_r, args.lora_alpha,
        args.lora_dropout, args.fusion, args.fusion_hidden, args.fusion_dropout,
        args.fusion_heads)
    # tau is the sigmoid temperature in s = sigmoid(cos / tau); keep it positive.
    log_tau = torch.nn.Parameter(torch.tensor(math.log(args.tau_init), device=args.device))

    train_ds = GroupDataset(train_groups, processor, args.max_images, args.max_queries)
    calib_ds = GroupDataset(calib_groups, processor, args.eval_max_images, args.max_queries)
    val_ds = GroupDataset(val_groups, processor, args.eval_max_images, args.max_queries)

    training_args = TrainingArguments(
        output_dir=run_dir,
        per_device_train_batch_size=args.batch_groups,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        num_train_epochs=args.epochs,
        logging_steps=20,
        seed=args.seed,
        bf16=args.amp,
        gradient_accumulation_steps=args.grad_accum,
        dataloader_num_workers=args.num_workers,
        device=args.device,
        mode=args.mode,
        clip_name=args.clip_name,
        fusion=args.fusion,
        lambda_pair=args.lambda_pair,
        lambda_list=args.lambda_list,
        lambda_hard=args.lambda_hard,
        hard_margin=args.hard_margin,
        hard_pair_gamma=args.hard_pair_gamma,
        pair_margin=args.pair_margin,
        pair_tau=args.pair_tau,
        list_tau=args.list_tau,
        huber_delta=args.huber_delta,
        select_metric=args.select_metric,
        eval_baseline=args.eval_baseline,
        raw_cli_args=vars(args),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collate,
        processor=processor,
        fusion=fusion,
        log_tau=log_tau,
        calib_dataset=calib_ds,
    )
    trainer.train()


if __name__ == "__main__":
    main()
