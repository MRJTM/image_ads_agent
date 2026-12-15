# -*- coding: utf-8 -*-
"""HF Trainer 形态的 CTR Reward Model 训练器（自有实现，不继承 transformers.Trainer）。

核心作用：
  按 HuggingFace `Trainer` API 形态封装 CTR within-ad pairwise 训练循环（`TrainingArguments` +
  `TrainerCallback` + `TrainerControl` + `Trainer.train()`），保证与原手写训练循环逐行数值等价
  （可通过 `/tmp/v3_verify_parity.py` 30 步对照校验）。各版本训练循环对照见 `code/reward/ctr/trainer/README.md`。

输入：
  - `model`：支持 `.score_units(unit_batch)` 与 `.trainable_parameters()` 的模型（当前为 `ctr_rm_v5.CTRRewardModelV5`）；
  - `args`：`TrainingArguments`（学习率、步数、warmup、梯度裁剪、评测/日志步频等）；
  - `train_dataset`：打包 dict `{"D": V5Data, "stream": PairStream, "t_ua", "t_ub", "t_y", "t_w"}`；
  - `val_fn` / `train_fn`：按步频调用的评测闭包，输出含 `inter_auc` / `cross_auc` / `iso_inter_auc` / `iso_cross_auc` 的 dict。

输出：
  - 写入 `output_dir/{train_log.jsonl, val_log.jsonl}`，并在 val `inter_auc` 严格更优时通过 `save_model()` 覆写 `ckpt.pt`；
  - `train()` 返回训练汇总 dict（`best_step`、`best_val_inter_auc`、`n_eval`、`n_ckpt` 与分段耗时）。

与其他模块的关系：
  - 依赖 `code/reward/ctr/data/dataset_v5.py`（懒加载 `_torch()`）与 `code/reward/ctr/model/ctr_rm_v5.py`
    （`pairwise_bce`、`BestTracker`、`save_ckpt`、`load_ckpt`）；
  - 当前由 `code/reward/ctr/train/train_ctr_rm_v5.py` 调用（v1–v4 训练循环差异见 `trainer/README.md`）；
  - **指纹耦合**：本文件位于 `train_ctr_rm_v5.CODE_FILES` 中，参与 run manifest 的 `code_md5` 计算，
    改动本文件会改变 manifest 并在非 `--redo` 续训时触发校验重跑。

不继承 transformers.Trainer 的原因：
1. 本仓库 CTR RM 不是 PreTrainedModel；
2. ckpt 是自定义 torch.save 格式且被 eval harness 依赖；
3. HF 的 AMP / 梯度累积语义会改变数值，导致历史 run 不可比。

因此按 HF Trainer API 形状实现，并将原训练循环原样搬入 Trainer.train()。
"""
from __future__ import annotations

import json
import hashlib
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from code.reward.ctr.data import dataset_v5 as DS
from code.reward.ctr.model import ctr_rm_v5 as M

STATE_FORMAT = "ctr_rm_trainer_state"
STATE_VERSION = 2
STATE_FILE = "trainer_state.pt"


class ResumeMismatch(RuntimeError):
    """`trainer_state.pt` 与当前配置/模型结构不一致：拒绝静默续训。

    `--resume auto` 会捕获它、打印差异后从头开始；显式 `--resume <path>` 直接抛出。
    """

    def __init__(self, message: str, diffs: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.diffs = dict(diffs or {})


def _md5_json(obj: Any) -> str:
    """稳定 JSON 序列化后的 md5（用于配置 / 模型结构指纹，不参与数值计算）。"""
    return hashlib.md5(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def resolve_resume(resume: str, out_dir: str, redo: bool = False):
    """把 `--resume` 解析成 `trainer_state.pt` 路径（或 None）。返回 `(path, reason)`。

    - 空字符串：从头开始，`reason=""`；
    - `auto`：`<out_dir>/trainer_state.pt` 存在就返回该路径，否则 `(None, 明确原因)`；
    - 显式路径：不存在直接抛 `FileNotFoundError`（路径写错不能悄悄从头开始）；
    - `redo=True`：无条件从头开始（与 `--resume` 冲突时 `--redo` 优先）。
    """
    resume = (resume or "").strip()
    if redo:
        return None, "--redo 指定：忽略断点、从头开始"
    if not resume:
        return None, ""
    if resume == "auto":
        p = os.path.join(out_dir, STATE_FILE)
        if not os.path.isfile(p):
            return None, f"--resume auto：{p} 不存在，从头开始"
        return p, ""
    p = os.path.abspath(os.path.expanduser(resume))
    if not os.path.isfile(p):
        raise FileNotFoundError(f"--resume 指定的 state 文件不存在：{p}")
    return p, ""


def _to_jsonable(x: Any) -> Any:
    """递归转成可 json 的类型：np 标量 → python，非有限 float → None。"""
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_to_jsonable(v) for v in x.tolist()]
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        x = float(x)
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    return x


def _dump_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(obj), f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _write_jsonl(f, rec: Dict[str, Any]) -> None:
    f.write(json.dumps(_to_jsonable(rec), ensure_ascii=False) + "\n")
    f.flush()


def lr_factor(step: int, total: int, warm: int) -> float:
    """前 warm 步线性升，之后 cosine 降。step 是 0 起的步号（本步更新前）。"""
    return (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def _fauc(d: Dict[str, Any], keys) -> str:
    return " ".join(f"{k[:-4]}={'n/a' if d.get(k) is None else format(d[k], '.4f')}" for k in keys)


@dataclass
class TrainingArguments:
    """HF 形态的训练超参配置。

    注意：`bf16`、`fp16`、`gradient_accumulation_steps`、`dataloader_num_workers`、`save_steps` 为 HF API 形状兼容字段，
    `Trainer.train()` 内部固定采用 fp32、单步反传（无梯度累积）与按 `eval_steps` 触发 `BestTracker` 选优存盘，
    以保证与历史训练循环逐位数值对齐。
    """
    output_dir: str
    per_device_train_batch_size: int = 128
    learning_rate: float = 1e-4
    weight_decay: float = 0.1
    num_train_steps: int = 0
    warmup: float = 0.05
    logging_steps: int = 100
    eval_steps: int = 200
    save_steps: int = 200
    seed: int = 42
    bf16: bool = False
    fp16: bool = False
    gradient_accumulation_steps: int = 1
    dataloader_num_workers: int = 0
    # CTR 训练所需补充字段
    max_grad_norm: float = 5.0
    score_bs: int = 512
    # 断点续训：每 state_every 步原子写 trainer_state.pt；0 = 跟 eval_steps 一致（默认 200）
    state_every: int = 0
    # 训练跑满 steps 后是否删除 trainer_state.pt（入口默认 True：已完成 run 用 done.json 标记，
    # 状态文件只在「中途被杀」时有意义，留着白占共享盘；Trainer 层默认 False 便于单测/调试）。
    clean_state: bool = False


@dataclass
class TrainerControl:
    """回调与主循环之间的控制标志容器：回调可置 `should_training_stop=True` 提前终止训练。"""
    should_log: bool = False
    should_evaluate: bool = False
    should_save: bool = False
    should_training_stop: bool = False


class TrainerCallback:
    """训练生命周期回调基类：子类按需覆写训练开始/步末/评测/存盘/结束钩子。"""

    def on_train_begin(self, args: TrainingArguments, state: Dict[str, Any], control: TrainerControl, **kwargs) -> None:
        """训练循环开始前触发（模型已进入 `train()` 态）。"""
        pass

    def on_step_end(self, args: TrainingArguments, state: Dict[str, Any], control: TrainerControl, **kwargs) -> None:
        """每步优化器更新后触发，此时 `control.should_evaluate`/`should_log` 已置位。"""
        pass

    def on_evaluate(self, args: TrainingArguments, state: Dict[str, Any], control: TrainerControl,
                    metrics: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        """每次验证评测写盘后触发，`metrics` 为当前步验证指标字典。"""
        pass

    def on_save(self, args: TrainingArguments, state: Dict[str, Any], control: TrainerControl, **kwargs) -> None:
        """`BestTracker` 判定新最优并保存 `ckpt.pt` 后触发。"""
        pass

    def on_train_end(self, args: TrainingArguments, state: Dict[str, Any], control: TrainerControl, **kwargs) -> None:
        """全部训练步结束（或因 `should_training_stop` 提前退出）后触发。"""
        pass


class Trainer:
    """HF 形态 CTR 训练器；核心训练循环与原 `train_one()` 逐行等价。

    构造参数：`model`、`args`（`TrainingArguments`）、`train_dataset`（含 `D`/`stream`/`t_ua`/`t_ub`/`t_y`/`t_w`）、
    `compute_loss`（默认 `ctr_rm_v5.pairwise_bce`）、可选 `optimizer`/`callbacks`/`val_fn`/`train_fn`/`ckpt_meta`；
    `eval_dataset`/`data_collator`/`lr_scheduler` 为 HF API 兼容占位（学习率由主循环按 `lr_factor` 手动更新）。
    """

    def __init__(
        self,
        model,
        args: TrainingArguments,
        train_dataset=None,
        eval_dataset=None,
        data_collator=None,
        compute_loss=None,
        compute_metrics=None,
        callbacks: Optional[List[TrainerCallback]] = None,
        optimizer=None,
        lr_scheduler=None,
        *,
        log_fn: Callable[[str], None] = print,
        val_fn: Optional[Callable[[Any], Dict[str, Any]]] = None,
        train_fn: Optional[Callable[[Any], Dict[str, Any]]] = None,
        ckpt_meta: Optional[Dict[str, Any]] = None,
        n_train_pairs: Optional[int] = None,
        metrics4: tuple = ("inter_auc", "cross_auc", "iso_inter_auc", "iso_cross_auc"),
    ):
        self.model = model
        self.args = args
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.data_collator = data_collator
        self.compute_loss = compute_loss or M.pairwise_bce
        self.compute_metrics = compute_metrics
        self.callbacks = list(callbacks or [])
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.log_fn = log_fn
        self.val_fn = val_fn
        self.train_fn = train_fn
        self.ckpt_meta = dict(ckpt_meta or {})
        self.n_train_pairs = n_train_pairs
        self.metrics4 = metrics4
        self.control = TrainerControl()
        self.state: Dict[str, Any] = {"global_step": 0, "best_step": None, "best_metric": None}
        self.log_history: List[Dict[str, Any]] = []
        # ---- 断点续训内部状态（train() 内维护；save_state() 落盘、load_state() 复原）
        self._base_lrs: Optional[List[float]] = None
        self._best = None
        self._run_loss: List[float] = []
        self._grad_norm = float("nan")
        self._n_eval = 0
        self._n_ckpt = 0
        self._step_secs = 0.0
        self._eval_secs = 0.0
        self._elapsed_s = 0.0
        self._is_resume = False
        self._pending_optimizer = None

    def _emit_cb(self, method: str, **kwargs) -> None:
        for cb in self.callbacks:
            getattr(cb, method)(self.args, self.state, self.control, **kwargs)

    def log(self, logs: Dict[str, Any]) -> None:
        """将一条训练或评测记录追加到内存 `self.log_history`。"""
        self.log_history.append(dict(logs))

    def save_model(self, output_dir: Optional[str] = None, **ckpt_kwargs) -> str:
        """保存轻量 `ckpt.pt`：含 `hp` 与 `D` 时走 `ctr_rm_v5.save_ckpt`（附词表/config/指纹，不含冻结大表），否则仅存 `state_dict`。"""
        torch = DS._torch()
        out_dir = output_dir or self.args.output_dir
        os.makedirs(out_dir, exist_ok=True)
        ckpt = os.path.join(out_dir, "ckpt.pt")
        meta = dict(self.ckpt_meta)
        meta.update(ckpt_kwargs)
        if "hp" in meta and "D" in meta:
            D = meta.pop("D")
            M.save_ckpt(
                ckpt,
                self.model,
                step=meta.pop("step"),
                seed=meta.pop("seed", self.args.seed),
                val=meta.pop("val", {}),
                train=meta.pop("train", {}),
                hp=meta.pop("hp"),
                inputs=D.cfg.inputs,
                text=D.cfg.text,
                ocr=bool(D.cfg.ocr),
                n_steps=meta.pop("n_steps", self.args.num_train_steps),
                id_vocab=D.vocab,
                tok_remap=torch.from_numpy(D.tok_remap) if D.tok_remap is not None else None,
                **meta,
            )
        else:
            torch.save(self.model.state_dict(), ckpt)
        return ckpt

    def load_model(self, path: str, tok_table=None, device=None):
        """从 `ckpt.pt` 复原模型（委托 `ctr_rm_v5.load_ckpt`）并替换 `self.model`。"""
        self.model = M.load_ckpt(path, tok_table=tok_table, device=device)[0]
        return self.model

    # ------------------------------------------------------------------ 断点续训
    def _stream_obj(self):
        """取出 `train_dataset` 里的 `PairStream`（没有则 None）。"""
        td = self.train_dataset
        if isinstance(td, dict):
            return td.get("stream")
        return getattr(td, "stream", None)

    def config_fingerprint(self) -> Dict[str, Any]:
        """当前配置 + 模型结构指纹；续训时与 `trainer_state.pt` 里保存的指纹逐字段比对。

        覆盖要求里的三类变化：总步数（`num_train_steps`）、batch、模型结构（`state_dict` 的
        键 / 形状 / dtype）；另外把 lr / wd / warmup / seed / eval_steps / logging_steps / n_train_pairs
        也纳入——这些变化会让「不中断」轨迹本身不同，续训就不能声称逐位一致。

        `fusion` 三项（`modality_dropout` / `plan_xattn` / `gate`）必须单独显式纳入：`modality_dropout`
        不改变任何张量，`model_structure_md5` 抓不到它——不写进来的话，同一目录里 p=0 与 p=0.15 两段会被
        `--resume auto` 拼成一条轨迹（前半段不 drop、后半段 drop，却声称逐位续训）。`fused_dim` 一并记下，
        便于人读（形状 md5 已隐含它）。
        """
        a = self.args
        shapes = []
        if self.model is not None:
            for k, v in self.model.state_dict().items():
                shapes.append([k, list(v.shape), str(v.dtype)])
        mcfg = getattr(self.model, "cfg", None)
        fusion = {
            "modality_dropout": float(getattr(mcfg, "modality_dropout", 0.0) or 0.0),
            "plan_xattn": bool(getattr(mcfg, "plan_xattn", False)),
            "gate": bool(getattr(mcfg, "gate", False)),
            "fused_dim": int(getattr(self.model, "fused_dim", 0) or 0),
        }
        return {
            "state_version": STATE_VERSION,
            "model_class": type(self.model).__name__,
            "model_structure_md5": _md5_json(shapes),
            "n_model_tensors": len(shapes),
            "fusion": fusion,
            "num_train_steps": int(a.num_train_steps),
            "per_device_train_batch_size": int(a.per_device_train_batch_size),
            "learning_rate": float(a.learning_rate),
            "weight_decay": float(a.weight_decay),
            "warmup": float(a.warmup),
            "max_grad_norm": float(a.max_grad_norm),
            "seed": int(a.seed),
            "eval_steps": int(a.eval_steps),
            "logging_steps": int(a.logging_steps),
            "n_train_pairs": None if self.n_train_pairs is None else int(self.n_train_pairs),
        }

    def _rng_state(self) -> Dict[str, Any]:
        """Python / numpy / torch(CPU+CUDA) 的全局 RNG 状态。"""
        torch = DS._torch()
        st = {"torch_cpu": torch.get_rng_state(), "python": random.getstate(), "numpy": np.random.get_state()}
        if torch.cuda.is_available():
            try:
                st["torch_cuda"] = [s.cpu() for s in torch.cuda.get_rng_state_all()]
            except Exception:  # noqa: BLE001  CUDA 不可用时不该阻断存盘
                pass
        return st

    def _restore_rng(self, st: Dict[str, Any]) -> None:
        if not st:
            return
        torch = DS._torch()
        if "torch_cpu" in st:
            torch.set_rng_state(st["torch_cpu"])
        if "python" in st:
            random.setstate(st["python"])
        if "numpy" in st:
            np.random.set_state(st["numpy"])
        if "torch_cuda" in st and torch.cuda.is_available():
            saved = list(st["torch_cuda"])
            if len(saved) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(saved)
            elif saved:
                # 换 pod 后卡数变了：只恢复 0 号卡；多卡 dropout 轨迹无法逐位复现，日志里明确提示
                torch.cuda.set_rng_state(saved[0])
                self.log_fn(f"[resume] 警告：CUDA 卡数由 {len(saved)} 变为 {torch.cuda.device_count()}，"
                            f"只恢复了 0 号卡 RNG；多卡续训不保证逐位一致")

    def save_state(self, output_dir: Optional[str] = None) -> str:
        """把**全训练状态**原子写入 `trainer_state.pt`（先写 `.tmp` 再 `os.replace`）。

        内容：model `state_dict`、optimizer、`global_step`、best tracker、`log_history`、
        pair stream 的 rng/置换游标、torch/numpy/python RNG、累计耗时与配置指纹。
        """
        torch = DS._torch()
        out_dir = output_dir or self.args.output_dir
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, STATE_FILE)
        tmp = path + ".tmp"
        payload: Dict[str, Any] = {
            "format": STATE_FORMAT,
            "version": STATE_VERSION,
            "fingerprint": self.config_fingerprint(),
            "state": dict(self.state),
            "log_history": list(self.log_history),
            "elapsed_s": float(self._elapsed_s),
            "buffers": {"run_loss": list(self._run_loss), "grad_norm": self._grad_norm,
                        "n_eval": int(self._n_eval), "n_ckpt": int(self._n_ckpt),
                        "step_secs": float(self._step_secs), "eval_secs": float(self._eval_secs)},
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if self.model is not None:
            payload["model"] = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        if self.optimizer is not None:
            payload["optimizer"] = self.optimizer.state_dict()
            payload["base_lrs"] = list(self._base_lrs if self._base_lrs is not None
                                       else [g["lr"] for g in self.optimizer.param_groups])
        if self._best is not None:
            payload["best_tracker"] = self._best.state()
        stream = self._stream_obj()
        if stream is not None:
            st: Dict[str, Any] = {"rng": stream.rng.bit_generator.state}
            if hasattr(stream, "_perm"):
                # 只恢复 rng 不够：当前 epoch 的置换与游标也必须复原，否则续训第一步的 batch 就变了
                st["perm"] = {k: np.asarray(v) for k, v in stream._perm.items()}
                st["cur"] = {k: int(v) for k, v in stream._cur.items()}
            payload["stream"] = st
        payload["rng"] = self._rng_state()
        torch.save(payload, tmp)
        os.replace(tmp, path)
        return path

    def _read_state(self, path: str) -> Dict[str, Any]:
        """读并校验 `trainer_state.pt`；格式不对 / 指纹不一致抛 `ResumeMismatch`。"""
        torch = DS._torch()
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or payload.get("format") != STATE_FORMAT:
            got = payload.get("format") if isinstance(payload, dict) else type(payload).__name__
            raise ResumeMismatch(f"{path} 不是 {STATE_FORMAT}（format={got!r}），拒绝当成续训状态")
        saved = payload.get("fingerprint") or {}
        cur = self.config_fingerprint()
        diffs = {k: [saved.get(k), cur.get(k)] for k in cur if saved.get(k) != cur.get(k)}
        if diffs:
            detail = ", ".join(f"{k}: {v[0]!r} -> {v[1]!r}" for k, v in diffs.items())
            raise ResumeMismatch(f"训练配置/模型结构指纹与 {path} 不一致（{detail}）", diffs)
        return payload

    def _apply_state(self, payload: Dict[str, Any]) -> None:
        """把已校验的 payload 应用到 model/optimizer/rng/stream/计数器。"""
        self.state = dict(payload.get("state") or self.state)
        self.log_history = list(payload.get("log_history") or [])
        if "model" in payload and self.model is not None:
            self.model.load_state_dict(payload["model"], strict=True)
        if "optimizer" in payload:
            if self.optimizer is not None:
                self.optimizer.load_state_dict(payload["optimizer"])
            else:
                self._pending_optimizer = payload["optimizer"]
        if payload.get("base_lrs"):
            self._base_lrs = [float(x) for x in payload["base_lrs"]]
        bt = payload.get("best_tracker")
        if bt:
            best = M.BestTracker(bt.get("mode", "max"))
            best.best_step = bt.get("best_step")
            best.best_val = bt.get("best_val")
            best.n_evals = int(bt.get("n_evals", 0))
            self._best = best
        buf = payload.get("buffers") or {}
        self._run_loss = list(buf.get("run_loss") or [])
        self._grad_norm = float(buf.get("grad_norm", float("nan")))
        self._n_eval = int(buf.get("n_eval", 0))
        self._n_ckpt = int(buf.get("n_ckpt", 0))
        self._step_secs = float(buf.get("step_secs", 0.0))
        self._eval_secs = float(buf.get("eval_secs", 0.0))
        self._elapsed_s = float(payload.get("elapsed_s", 0.0))
        st = payload.get("stream")
        stream = self._stream_obj()
        if st and stream is not None:
            stream.rng.bit_generator.state = st["rng"]
            if "perm" in st:
                stream._perm = {k: np.asarray(v, np.int64) for k, v in st["perm"].items()}
                stream._cur = {k: int(v) for k, v in (st.get("cur") or {}).items()}
        self._restore_rng(payload.get("rng") or {})

    def load_state(self, path: str) -> Dict[str, Any]:
        """从 `trainer_state.pt` 恢复全状态（含 model/optimizer/rng/stream），返回 `self.state`。

        与旧版不同：必须是本 Trainer 写出的带指纹格式；旧格式 / 损坏 / 配置变化都抛 `ResumeMismatch`。
        """
        payload = self._read_state(path)
        self._apply_state(payload)
        return self.state

    def _sync_run_state(self, *, run_loss, grad_norm, n_eval, n_ckpt, step_secs, eval_secs, t1) -> None:
        """把主循环里的累计量同步到实例属性上，供 `save_state()` 读取。"""
        self._run_loss = list(run_loss)
        self._grad_norm = float(grad_norm)
        self._n_eval = int(n_eval)
        self._n_ckpt = int(n_ckpt)
        self._step_secs = float(step_secs)
        self._eval_secs = float(eval_secs)
        self._elapsed_s = float(time.time() - t1)

    @staticmethod
    def _rollback_uncommitted_log(path: str, max_step: int) -> int:
        """丢弃日志里 `step > max_step` 的记录（上次 state 落盘之后、未提交的尾巴）。

        已提交的历史一条不删；只回滚 checkpoint 之后可能重复的尾部，保证续训后 step 连续无重复。
        返回丢弃条数（截断的末行 / 非法 JSON 也算未提交）。
        """
        if not os.path.isfile(path):
            return 0
        keep, dropped = [], 0
        with open(path, encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if not s:
                    continue
                try:
                    step = int(json.loads(s).get("step", -1))
                except (ValueError, TypeError, AttributeError):
                    dropped += 1
                    continue
                if step <= int(max_step):
                    keep.append(s)
                else:
                    dropped += 1
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for s in keep:
                f.write(s + "\n")
        os.replace(tmp, path)
        return dropped

    def evaluate(self, eval_dataset=None) -> Dict[str, Any]:
        """执行一次验证评测（优先 `val_fn`，次选 `compute_metrics`），返回可 JSON 化的指标 dict。"""
        if self.val_fn is not None:
            return _to_jsonable(self.val_fn(self.model))
        if self.compute_metrics is not None:
            return _to_jsonable(self.compute_metrics(self.model, eval_dataset or self.eval_dataset))
        return {}

    def predict(self, dataset) -> Dict[str, Any]:
        """在 eval 模式下按 `score_bs` 批量为 `(V5Data, unit_ids)` 打分，返回 `{"units", "predictions"}` 并恢复原训练态。"""
        torch = DS._torch()
        D, units = dataset
        was = self.model.training
        self.model.eval()
        units_arr = np.asarray(units, np.int64)
        out = []
        with torch.no_grad():
            for i in range(0, len(units_arr), int(self.args.score_bs)):
                u = torch.from_numpy(units_arr[i:i + self.args.score_bs]).to(D.dev)
                out.append(self.model.score_units(D.unit_batch(u)).float().cpu().numpy())
        self.model.train(was)
        scores = np.concatenate(out) if out else np.zeros(0, np.float32)
        return {"units": units_arr, "predictions": scores}

    def train(self, resume_from_checkpoint: Optional[str] = None, resume_auto: bool = False) -> Dict[str, Any]:
        """执行 `num_train_steps` 步 within-ad pairwise 训练循环：warmup+cosine 调 lr、梯度裁剪、定期日志与 val `inter_auc` 选优存盘。

        `resume_from_checkpoint`：`trainer_state.pt` 路径。恢复 model/optimizer/rng/pair stream/best tracker
        后从 `global_step` 继续（不是从头再跑）。`resume_auto=True` 时，文件损坏 / 指纹不一致会**打印原因并
        从头开始**；默认 `False`（显式路径）则直接抛 `ResumeMismatch`，绝不静默降级。

        若全程 val `inter_auc` 无有限值，写 `done.json(status='invalid_selection')` 并抛 `RuntimeError`。
        返回包含 `best_step`、`best_val_inter_auc`、`n_eval`、`n_ckpt` 与耗时的字典。
        """
        torch = DS._torch()
        args = self.args
        out_dir = args.output_dir
        os.makedirs(out_dir, exist_ok=True)
        steps = int(args.num_train_steps)
        seed = int(args.seed)
        batch = int(args.per_device_train_batch_size)
        warm = max(1, int(args.warmup * steps))

        # 优化器必须先建好，load_state 才能把 optimizer state 装回去
        opt = self.optimizer
        if opt is None:
            opt = torch.optim.AdamW(self.model.trainable_parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
            self.optimizer = opt
        if self._pending_optimizer is not None:
            opt.load_state_dict(self._pending_optimizer)
            self._pending_optimizer = None

        # ---- 续训：校验指纹 → 应用全状态 → 从 global_step 继续
        start_step = 0
        self._is_resume = False
        if resume_from_checkpoint:
            try:
                payload = self._read_state(resume_from_checkpoint)
            except Exception as e:  # noqa: BLE001
                if not resume_auto:
                    raise
                self.log_fn(f"[resume] auto 忽略 {resume_from_checkpoint} 并从头开始："
                            f"{type(e).__name__}: {e}")
            else:
                self._apply_state(payload)          # 这里的失败（模型不兼容等）不静默吞掉
                start_step = int(self.state.get("global_step", 0))
                self._is_resume = True
                self.log_fn(f"[resume] 从 {resume_from_checkpoint} 恢复：global_step={start_step}/{steps}，"
                            f"best@{self.state.get('best_step')}，日志追加不截断")
        base_lrs = [float(x) for x in (self._base_lrs if self._base_lrs is not None
                                       else [g["lr"] for g in opt.param_groups])]
        self._base_lrs = list(base_lrs)

        # train_dataset 为 dict: {"D": D, "stream": stream, "t_ua": t_ua, "t_ub": t_ub, "t_y": t_y, "t_w": t_w}
        td = self.train_dataset
        D = td["D"]
        stream = td["stream"]
        t_ua = td["t_ua"]
        t_ub = td["t_ub"]
        t_y = td["t_y"]
        t_w = td["t_w"]
        dev = D.dev
        n_tr_use = int(self.n_train_pairs if self.n_train_pairs is not None else len(t_ua))

        best = self._best if self._best is not None else M.BestTracker("max")
        self._best = best
        n_eval, n_ckpt = self._n_eval, self._n_ckpt
        run_loss: List[float] = list(self._run_loss)
        grad_norm = self._grad_norm
        step_secs, eval_secs = self._step_secs, self._eval_secs
        t1 = time.time() - (self._elapsed_s if self._is_resume else 0.0)
        self.model.train()
        self._emit_cb("on_train_begin")

        state_every = int(args.state_every) or int(args.eval_steps)
        if state_every <= 0:
            state_every = steps
        if self._is_resume:
            for fn in ("train_log.jsonl", "val_log.jsonl"):
                dropped = self._rollback_uncommitted_log(os.path.join(out_dir, fn), start_step)
                if dropped:
                    self.log_fn(f"[resume] {fn} 丢弃 {dropped} 条未提交记录（step > {start_step}），"
                                f"已提交历史保留")
        log_mode = "a" if self._is_resume else "w"

        with open(os.path.join(out_dir, "train_log.jsonl"), log_mode, encoding="utf-8") as f_tr, \
                open(os.path.join(out_dir, "val_log.jsonl"), log_mode, encoding="utf-8") as f_va:
            for step in range(start_step, steps):
                # 步前手动按 lr_factor 更新每个 param_group 的学习率（不走 PyTorch LR scheduler，确保与旧循环逐位一致）
                for g, b in zip(opt.param_groups, base_lrs):
                    g["lr"] = b * lr_factor(step, steps, warm)
                t_step = time.time()
                rows = torch.from_numpy(stream.next()).to(dev)
                k = len(rows)
                # 左右两侧 unit 合并成一次 2k 前向以最大化 batch 吞吐，再按 [:k] / [k:] 拆回 pairwise 双方分数
                s = self.model.score_units(D.unit_batch(torch.cat([t_ua[rows], t_ub[rows]])))
                loss = self.compute_loss(s[:k], s[k:], t_y[rows], t_w[rows])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.trainable_parameters(), args.max_grad_norm))
                opt.step()
                run_loss.append(float(loss.detach()))
                step_secs += time.time() - t_step
                ev = step + 1
                self.state["global_step"] = ev
                is_eval = ev % args.eval_steps == 0 or ev == steps
                is_log = is_eval or ev % args.logging_steps == 0
                self.control.should_evaluate = is_eval
                self.control.should_log = is_log
                self.control.should_save = False
                self._emit_cb("on_step_end")

                if is_log:
                    rec = {
                        "step": ev,
                        "lr": opt.param_groups[0]["lr"],
                        "loss": float(np.mean(run_loss)),
                        "grad_norm": grad_norm,
                        "epoch": round(ev * batch / max(1, n_tr_use), 4),
                        "secs_per_step": round(step_secs / ev, 4),
                        "elapsed_s": round(time.time() - t1, 1),
                    }
                    run_loss = []
                if not is_eval:
                    if ev % args.logging_steps == 0:
                        rec["kind"] = "loss"
                        self.log(rec)
                        _write_jsonl(f_tr, rec)
                    if ev % state_every == 0 or ev == steps:
                        self._sync_run_state(run_loss=run_loss, grad_norm=grad_norm, n_eval=n_eval,
                                             n_ckpt=n_ckpt, step_secs=step_secs, eval_secs=eval_secs, t1=t1)
                        self.save_state(out_dir)
                    continue

                # ---- 监控：train 采样 + val；val inter-AUC 选模
                n_eval += 1
                t_ev = time.time()
                rec_tr = dict(rec, kind="auc", **_to_jsonable(self.train_fn(self.model)))
                rec_va = {"step": ev, **_to_jsonable(self.val_fn(self.model))}
                rec_va["eval_s"] = round(time.time() - t_ev, 2)
                eval_secs += time.time() - t_ev
                is_best = best.update(ev, rec_va.get("inter_auc"))
                self.control.should_save = bool(is_best)
                if is_best:
                    n_ckpt += 1
                    self.save_model(
                        out_dir,
                        D=D,
                        step=ev,
                        seed=seed,
                        val=rec_va,
                        train=rec_tr,
                        n_steps=steps,
                        created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                    )
                    self._emit_cb("on_save")
                self.state["best_step"] = best.best_step
                self.state["best_metric"] = best.best_val
                rec_va.update(
                    is_best=is_best,
                    best_step=best.best_step,
                    best_inter_auc=best.best_val,
                    elapsed_s=round(time.time() - t1, 1),
                )
                self.log(rec_tr)
                _write_jsonl(f_tr, rec_tr)
                _write_jsonl(f_va, rec_va)
                self._emit_cb("on_evaluate", metrics=rec_va)
                self.log_fn(
                    f"[s{seed}] step {ev}/{steps} loss {rec['loss']:.4f} gnorm {grad_norm:.2f} | "
                    f"train(n={rec_tr.get('n_pairs')}) "
                    + _fauc(rec_tr, ("inter_auc", "cross_auc", "overall_auc"))
                    + " | val "
                    + _fauc(rec_va, self.metrics4 + ("overall_auc",))
                    + (f"  ★best@{ev}" if is_best else f"  (best@{best.best_step}:{best.best_val})")
                    + f"  {rec['secs_per_step']:.3f}s/step"
                )
                if ev % state_every == 0 or ev == steps:
                    self._sync_run_state(run_loss=run_loss, grad_norm=grad_norm, n_eval=n_eval,
                                         n_ckpt=n_ckpt, step_secs=step_secs, eval_secs=eval_secs, t1=t1)
                    self.save_state(out_dir)
                if self.control.should_training_stop:
                    break

        train_secs = time.time() - t1
        self._emit_cb("on_train_end")

        if best.best_step is None:
            done = os.path.join(out_dir, "done.json")
            _dump_json(
                done,
                {
                    "status": "invalid_selection",
                    "seed": int(seed),
                    "steps": steps,
                    "best_step": None,
                    "best_val_inter_auc": None,
                    "manifest": self.ckpt_meta.get("seed_man"),
                    "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
            )
            raise RuntimeError(f"[s{seed}] val inter-AUC 全部无定义（没有有限值），无法选模")

        # 已跑满 steps：状态文件只在「中途被杀」时有用，入口（clean_state=True）删掉省共享盘；
        # 提前 stop 的训练不删，保证还能接着续。
        if args.clean_state and int(self.state.get("global_step", 0)) >= steps:
            sp = os.path.join(out_dir, STATE_FILE)
            if os.path.isfile(sp):
                try:
                    os.remove(sp)
                    self.log_fn(f"[resume] 已跑满 {steps} 步，删除 {STATE_FILE}（完成标记看 done.json）")
                except OSError as e:  # noqa: BLE001  删不掉不影响训练结果
                    self.log_fn(f"[resume] 已跑满 {steps} 步，但删除 {sp} 失败：{e}")

        self.log_fn(
            f"[s{seed}] 训练完 {train_secs:.0f}s（训练步 {train_secs - eval_secs:.0f}s + 评测 {eval_secs:.0f}s）；"
            f"评测 {n_eval} 次、存 ckpt {n_ckpt} 次；best step {best.best_step} val inter-AUC {best.best_val}"
        )
        return {
            "best_step": best.best_step,
            "best_val_inter_auc": best.best_val,
            "n_eval": n_eval,
            "n_ckpt": n_ckpt,
            "train_secs": train_secs,
            "eval_secs": eval_secs,
            "step_secs": step_secs,
        }


__all__ = [
    "TrainingArguments",
    "TrainerCallback",
    "TrainerControl",
    "Trainer",
    "lr_factor",
    "ResumeMismatch",
    "resolve_resume",
    "STATE_FILE",
    "STATE_FORMAT",
    "STATE_VERSION",
]
