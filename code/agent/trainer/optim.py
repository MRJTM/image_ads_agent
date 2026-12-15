"""Optimizer registry shared by ``trainer/`` and the multinode FedAvg layer.

GRPOTrainer registers its optimizer here after construction; ``FedAvgSync`` calls
``reset_registered_optimizers`` after it swaps averaged LoRA weights underneath
the optimizer, because AdamW's ``exp_avg`` / ``exp_avg_sq`` then describe weights
that no longer exist (``RL_FEDAVG_RESET_OPT=0`` restores the old behaviour).

This module is deliberately stdlib-only and lives in ``trainer/`` so the trainer
never imports a training entry (``code/agent/train``): the entry layer imports
this registry, not the other way round.
"""
from __future__ import annotations

import os
from typing import Any, List

_OPTIMIZERS: List[Any] = []


def register_optimizer(opt: Any) -> None:
    """登记 ``GRPOTrainer`` 的优化器（按对象身份去重），供 FedAvg 合并后清空陈旧动量。"""
    if opt is not None and all(opt is not o for o in _OPTIMIZERS):
        _OPTIMIZERS.append(opt)


def reset_registered_optimizers() -> int:
    """清空所有已登记 AdamW 优化器的动量状态（``exp_avg`` / ``exp_avg_sq``），返回重置个数。"""
    n = 0
    for opt in _OPTIMIZERS:
        try:
            opt.state.clear()
            n += 1
        except Exception:  # noqa: BLE001 - a fake/mocked optimizer is fine
            pass
    return n


def _reset_opt_enabled() -> bool:
    """``RL_FEDAVG_RESET_OPT`` 开关（默认开启；0/false/no/off 关闭）。"""
    return os.environ.get("RL_FEDAVG_RESET_OPT", "1").strip().lower() not in (
        "0", "false", "no", "off")