#!/usr/bin/env python3
"""GRPO 规划策略模型包装器（Qwen3-VL-8B-Instruct + LLM LoRA）。

核心作用：
  封装多模态规划策略 ``PlannerPolicy``，负责：
  1) 复用推理侧 ``code/agent/inference/planner.py`` 将 ``case`` 编码为图文多模态 prompt 张量；
  2) 批量自回归采样 ``G`` 条 JSON 规划 completion 并记录采样时的逐 token ``old_logprobs``；
  3) 在训练阶段做可微前向，计算当前策略的逐 token ``log p(token)``（支持单条与整组 padding 批算）；
  4) 通过临时关闭 LoRA adapter（``disable_adapter()``）复用同一份冻结基座计算参考策略（REF）的逐 token logprob。

输入：
  - ``case`` 字典（来自 ``code/agent/data/dataset.py`` 产出的 ``cases.json`` / ``train_cases_noleak.json``，
    含 ``query``、``product``、``reference_images`` 等字段）。
  - 编码后输入字典 ``inputs``：
    ``input_ids [1, P]``、``attention_mask [1, P]``、``pixel_values [N_patches, D_patch]``、
    ``image_grid_thw [N_img, 3]``，外加元信息 ``_prompt_text``（不送入模型）。
  - 已有 completion token 序列 ``token_ids``（长度 ``L``，或批算列表 ``[L_0, ..., L_{G-1}]``）。

输出：
  - ``sample()`` 返回 bundle 字典：含 ``inputs``、``prompt_len``、``candidates`` 与 ``G`` 条
    ``{"index", "text", "token_ids", "old_logprobs", "gen_seconds"}``，交由下游解析、渲染/打分并算 GRPO 损失。
  - ``completion_logprobs()`` / ``completion_logprobs_batch()`` 返回逐 token 可微 logprob 张量
    （每条形状 ``[L_i]``，float32），供 ``GRPOTrainer._case_loss`` 计算 PPO ratio 与 KL 惩罚。
  - 注：本类不包含外部打分头（CTR/相关性打分分别由 ``PlanRM`` 与 ``score_carousel`` 完成），
    本类的“打分”链路是 **多模态 prompt + completion -> LM head 尾部 logits ``[B, maxlen, V]`` -> 逐 token logprob ``[L_i]``**。

行为策略与参考策略（REF）参数共享/冻结关系：
  - 基座 ``Qwen3VLForConditionalGeneration`` 全量冻结（包括视觉塔，除非显式传 ``train_vision=True``）；
  - 仅在 ``.language_model.`` 下的 7 类线性层（``q/k/v/o/gate/up/down_proj``）挂载可训练 LoRA adapter；
  - REF 策略并不在显存中拷贝第二份 8B 模型，而是在 ``ref_completion_logprobs*`` 中切到 ``eval()`` +
    ``torch.no_grad()`` + ``self.model.disable_adapter()``，直接复用同一份冻结基座权重。

与其他模块的关系：
  - 依赖 ``code/agent/inference/planner.py`` 构造候选图与 Qwen 对话消息，保证训练与推理 prompt 分布完全一致。
  - 由 ``code/agent/train/train_planner_policy_step.py`` 实例化（使用 vLLM 采样时会被 ``VllmPolicy`` 包装，
    但训练 logprob/反传仍直接走本类）。
  - 被 ``code/agent/trainer/planner_policy_trainer.py``、``code/agent/trainer/scheduler.py`` 与
    ``code/agent/train/train_planner_policy_multinode.py`` 调用采样、算 logprob、保存/校验 LoRA 指纹。
"""
from __future__ import annotations

import glob
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from code.agent.inference import planner

DEFAULT_QWEN_CACHE = "/mnt/bn/genai-global-apply-ml/zhijie/hf_cache"
QWEN_SNAPSHOT_GLOB = "hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/*"
LORA_TARGET_SUFFIXES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)


def find_qwen_dir() -> str:
    """按优先级在本地磁盘定位 Qwen3-VL-8B-Instruct 权重快照目录（完全离线，不访问网络）。

    查找顺序：环境变量 ``QWEN_VL_DIR`` -> ``HF_HOME`` -> ``DEFAULT_QWEN_CACHE`` ->
    ``~/.cache/huggingface`` -> 仓库 ``.hf_cache``，以存在 ``config.json`` 为有效标志。

    返回：
      str: 本地模型目录的绝对路径；找不到时抛出 ``FileNotFoundError``。
    """
    env = os.environ.get("QWEN_VL_DIR")
    if env and os.path.isfile(os.path.join(env, "config.json")):
        return os.path.abspath(env)
    roots = [
        os.environ.get("HF_HOME"),
        DEFAULT_QWEN_CACHE,
        os.path.expanduser("~/.cache/huggingface"),
        os.path.join(REPO_ROOT, ".hf_cache"),
    ]
    for root in roots:
        if not root:
            continue
        for d in sorted(glob.glob(os.path.join(root, QWEN_SNAPSHOT_GLOB))):
            if os.path.isfile(os.path.join(d, "config.json")):
                return os.path.abspath(d)
    raise FileNotFoundError(
        "Qwen3-VL-8B-Instruct snapshot not found; set QWEN_VL_DIR or HF_HOME"
    )


def lora_target_modules(model) -> List[str]:
    """筛选语言模型内部全部目标 ``nn.Linear`` 模块全名，显式排除视觉塔（visual tower）。

    只匹配路径含 ``.language_model.`` 且末段在 ``LORA_TARGET_SUFFIXES`` 中的线性层，
    保证视觉投影层不被意外注入 LoRA。

    返回：
      list[str]: 传给 ``peft.LoraConfig(target_modules=...)`` 的完整模块名列表。
    """
    import torch

    names: List[str] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if ".language_model." not in name:
            continue
        if name.rsplit(".", 1)[-1] in LORA_TARGET_SUFFIXES:
            names.append(name)
    if not names:
        raise RuntimeError("no LLM linear modules found for LoRA; check model naming")
    return names


class PlannerPolicy:
    """Qwen3-VL-8B + LoRA 多模态规划策略封装，统一提供采样、可微 logprob 与 REF logprob 接口。

    参数：
      model_dir (str | None): 本地 Qwen3-VL-8B 目录，``None`` 时自动调用 ``find_qwen_dir()``。
      device (str): 模型所在设备（如 ``"cuda:0"`` 或调试用 ``"cpu"``）。
      lora_r / lora_alpha / lora_dropout: LoRA 秩、缩放系数与 dropout（RL 训练期要求 dropout=0）。
      train_vision (bool): 是否同时解冻 ``.visual.`` 参数，默认 ``False``（仅训 LLM LoRA）。
      max_new_tokens (int): 自回归解码最大生成 token 数。
      policy_batch (int): 单次解码批大小；``0`` 表示将整组 ``G`` 条合并在一个 batch 解码。
      logprob_batch (bool): 是否用单次 padded forward 批算整组 completion logprob。
      logprob_chunk (int): 批算 logprob 时的分块上限（``0`` 不分块；显存紧张时设为更小值回退）。
      grad_checkpointing (bool): 训练前向时是否在 decoder 层启用非重入激活检查点以省显存。
      load (bool): 构造时是否立即加载权重（单测 mock 可设 ``False``）。
    """

    def __init__(self, model_dir: Optional[str] = None, device: str = "cuda:0",
                 lora_r: int = 16, lora_alpha: int = 32,
                 lora_dropout: float = 0.0, train_vision: bool = False,
                 max_new_tokens: int = 1024, policy_batch: int = 0,
                 logprob_batch: bool = True, logprob_chunk: int = 0,
                 grad_checkpointing: bool = True, load: bool = True):
        import torch

        self.torch = torch
        self.model_dir = model_dir or find_qwen_dir()
        self.device = device
        self.max_new_tokens = int(max_new_tokens)
        # Checkpoint every decoder layer during the training forward; without
        # it the 8B activations for a (4 completions x long prompt) batch alone
        # exceed a 80G card.  Sampling never uses it (see .eval()).
        self.grad_checkpointing = bool(grad_checkpointing)
        # 0 = auto: batch all G plans of a case in one generate call.
        self.policy_batch = int(policy_batch)
        self.logprob_batch = bool(logprob_batch)
        # 0 = one forward for the whole group; >0 splits it (VRAM fallback).
        self.logprob_chunk = int(logprob_chunk)
        self.train_vision = bool(train_vision)
        self.processor = None
        self.model = None
        if load:
            self.load(lora_r, lora_alpha, lora_dropout)

    # ------------------------------------------------------------------
    # Loading / adapters
    # ------------------------------------------------------------------
    def load(self, lora_r: int, lora_alpha: int, lora_dropout: float) -> None:
        """加载本地 Qwen3-VL-8B 基座与 Processor，按固定种子初始化 LLM LoRA 并启用梯度检查点。

        注意：在多节点 FedAvg 场景下，所有 rank 必须在创建 LoRA 前用同一 ``RL_LORA_INIT_SEED`` 设种，
        确保初始 LoRA 权重逐字节一致；随后默认切到 ``eval()`` 状态等待采样或训练切换。
        """
        import torch
        # accelerate 1.16.0 has an internal cycle: if transformers.generation
        # imports accelerate.hooks first, accelerate.utils -> bnb -> big_modeling
        # sees a half-initialized module and ImportError.  Importing accelerate
        # up front takes the safe order (accelerator -> utils -> big_modeling).
        # Its optional sagemaker config imports boto3 whenever the *image's*
        # dist-packages exposes it; that copy is ABI-incompatible with the venv's
        # urllib3/cryptography, so keep that optional path inert.
        import importlib.machinery as _machinery
        import sys as _sys
        import types as _types
        _b3 = _types.ModuleType("boto3")
        _b3.__spec__ = _machinery.ModuleSpec("boto3", None)
        _sys.modules.setdefault("boto3", _b3)
        try:
            import accelerate  # noqa: F401
        except Exception as e:  # noqa: BLE001
            print(f"[rl.policy] accelerate pre-import failed: {e!r}", flush=True)
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        from peft import LoraConfig, get_peft_model

        t0 = time.time()
        # bf16 CPU matmul is painfully slow on some sklearn/oneDNN builds; the
        # debug path on a CPU-only devbox uses fp32 instead.
        cpu = str(self.device).startswith("cpu")
        dtype = torch.float32 if cpu else torch.bfloat16
        print(f"[rl.policy] loading {self.model_dir} on {self.device} "
              f"({'fp32' if cpu else 'bf16'})", flush=True)
        self.processor = AutoProcessor.from_pretrained(self.model_dir)
        kwargs: Dict[str, Any] = {} if cpu else {"device_map": self.device}
        try:
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                self.model_dir, dtype=dtype, **kwargs)
        except TypeError:  # transformers < 5 spells it torch_dtype
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                self.model_dir, torch_dtype=dtype, **kwargs)
        if cpu:
            model.to("cpu")

        targets = lora_target_modules(model)
        cfg = LoraConfig(
            r=int(lora_r), lora_alpha=int(lora_alpha),
            lora_dropout=float(lora_dropout), bias="none",
            target_modules=targets, task_type="CAUSAL_LM",
        )
        # P1-4: every rank must start from byte-identical LoRA weights, else the
        # first FedAvg merge averages four different models.  Seed right before
        # adapter creation; RL_LORA_INIT_SEED=0 disables the extra seeding and
        # restores the old per-rank random init.  The generator API is used
        # instead of torch.manual_seed because the latter imports torch._dynamo,
        # which fails to re-register ``_inductor_test`` on some images.
        init_seed = int(os.environ.get("RL_LORA_INIT_SEED", "20261130"))
        if init_seed:
            torch.default_generator.manual_seed(init_seed)
            try:
                if torch.cuda.is_available():
                    for gen in torch.cuda.default_generators:
                        gen.manual_seed(init_seed)
            except Exception as e:  # noqa: BLE001 - CPU seeding already done
                print(f"[rl.policy] cuda seed skipped: {e!r}", flush=True)
        self.lora_init_seed = init_seed
        self.model = get_peft_model(model, cfg)
        if self.train_vision:
            for name, p in self.model.named_parameters():
                if ".visual." in name:
                    p.requires_grad = True
        self._enable_grad_checkpointing()
        self.eval()
        n_train = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"[rl.policy] ready in {time.time() - t0:.1f}s; "
              f"lora_targets={len(targets)} trainable={n_train / 1e6:.2f}M "
              f"vision={'train' if self.train_vision else 'frozen'} "
              f"grad_ckpt={'on' if self.grad_checkpointing else 'off'}", flush=True)

    def trainable_parameters(self):
        """返回所有 ``requires_grad=True`` 的参数列表（默认仅含 LLM LoRA 权重）供 AdamW 优化。"""
        return [p for p in self.model.parameters() if p.requires_grad]

    def lora_norm(self) -> float:
        """计算全部 LoRA 参数（键名含 ``lora_``）拼接后的全局 L2 范数（用于监控策略是否更新/冻结）。"""
        import torch
        total = 0.0
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                if "lora_" in name:
                    total += float(p.detach().float().pow(2).sum().item())
        return total ** 0.5

    def adapter_fingerprint(self) -> str:
        """对全部 LoRA 张量（排序后的参数名 + 原始字节）计算 SHA-256 指纹。

        P1-4：多机启动时各 rank 用同一 ``RL_LORA_INIT_SEED`` 初始化后必须得到完全相同的指纹；
        ``train_planner_policy_multinode.log_adapter_fingerprint`` 据此拦截初始权重不一致的集群。
        """
        import hashlib

        import torch

        h = hashlib.sha256()
        with torch.no_grad():
            for name, p in sorted(self.model.named_parameters()):
                if "lora_" not in name:
                    continue
                h.update(name.encode())
                h.update(p.detach().cpu().contiguous().view(-1).numpy().tobytes())
        return h.hexdigest()

    def save_adapter(self, out_dir: str) -> None:
        """仅将 PEFT LoRA adapter 权重与配置保存到 ``out_dir``（不重复保存 8B 基座）。"""
        os.makedirs(out_dir, exist_ok=True)
        self.model.save_pretrained(out_dir)
        print(f"[rl.policy] adapter saved -> {out_dir}", flush=True)

    # ------------------------------------------------------------------
    # Gradient checkpointing / VRAM guards
    # ------------------------------------------------------------------
    def _base_model(self):
        try:
            return self.model.get_base_model()
        except Exception:  # noqa: BLE001
            return self.model

    def _visual_module(self):
        base = self._base_model()
        return getattr(base, "visual", None) or getattr(
            getattr(base, "model", None), "visual", None)

    def _enable_grad_checkpointing(self) -> None:
        """Opt into per-layer activation checkpointing (non-reentrant).

        transformers only checkpoints a layer while ``layer.training`` is true,
        so ``train()``/``eval()`` also flip the flags; sampling therefore never
        pays the recompute cost.
        """
        if not self.grad_checkpointing or self.model is None:
            return
        try:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            self.model.enable_input_require_grads()
        except Exception as e:  # noqa: BLE001
            print(f"[rl.policy] gradient checkpointing unavailable: {e!r}",
                  flush=True)
            self.grad_checkpointing = False
            return
        self._set_grad_checkpointing(False)

    def _set_grad_checkpointing(self, on: bool) -> None:
        if not self.grad_checkpointing or self.model is None:
            return
        for mod in self.model.modules():
            if hasattr(mod, "gradient_checkpointing"):
                mod.gradient_checkpointing = bool(on)
        if on:
            # The vision tower is frozen; recomputing it buys nothing.
            visual = self._visual_module()
            if visual is not None:
                for mod in visual.modules():
                    if hasattr(mod, "gradient_checkpointing"):
                        mod.gradient_checkpointing = False

    def train(self) -> None:
        """切换策略到训练模式：开启 LLM 激活检查点并将冻结视觉塔切回 ``eval()``。

        HF transformers 要求整个外层模型处于 ``train`` 状态才会真正触发 gradient checkpointing；
        因此先全局 ``self.model.train()``，再把视觉塔切回 ``eval()`` 并只对语言模型层打开检查点。
        """
        self.model.train()
        visual = self._visual_module()
        if visual is not None:
            visual.eval()
        self._set_grad_checkpointing(True)

    def eval(self) -> None:
        """切换策略到推理/采样模式，并关闭所有层的 gradient checkpointing 以免采样期产生重算开销。"""
        self.model.eval()
        self._set_grad_checkpointing(False)

    def log_mem(self, tag: str, **extra: Any) -> None:
        """打印策略卡的 CUDA 显存分配与峰值状态（仅诊断用途，异常静默忽略）。"""
        try:
            torch = self.torch
            if not torch.cuda.is_available() or str(self.device) == "cpu":
                return
            free, total = torch.cuda.mem_get_info(self.device)
            alloc = torch.cuda.memory_allocated(self.device)
            peak = torch.cuda.max_memory_allocated(self.device)
            bits = " ".join(f"{k}={v}" for k, v in extra.items())
            print(f"[rl.mem] {tag} {self.device} "
                  f"free={free / 2 ** 30:.2f}GiB total={total / 2 ** 30:.2f}GiB "
                  f"alloc={alloc / 2 ** 30:.2f}GiB peak={peak / 2 ** 30:.2f}GiB"
                  + (f" {bits}" if bits else ""), flush=True)
        except Exception:  # noqa: BLE001 - diagnostics must never break training
            pass

    # ------------------------------------------------------------------
    # Prompt (reuse planner.py)
    # ------------------------------------------------------------------
    def build_prompt(self, case: Dict[str, Any]):
        """复用 ``planner.py`` 将单个 case 转为多模态对话消息、参考缩略图列表与候选图元数据。

        最多附带 ``planner.VL_MAX_IMAGES`` 张缩略图；单张图读取失败时仅跳过图像，仍保留其 caption。

        返回：
          tuple[list[dict], list[PIL.Image], list[dict]]: ``(messages, images, candidates)``。
        """
        candidates = planner.build_candidates(case)
        attached: List[Tuple[Dict[str, Any], Any]] = []
        for cand in candidates[:planner.VL_MAX_IMAGES]:
            try:
                attached.append((cand, planner._thumbnail(cand["local_path"])))
            except Exception as e:  # noqa: BLE001 - caption still usable
                print(f"[rl.policy] {case.get('carousel_id')} cannot read "
                      f"{cand['local_path']}: {e!r}", flush=True)
        payload = planner.build_case_payload(case, candidates)
        messages = planner._qwen_initial_messages(payload, attached)
        images = [img for _, img in attached]
        return messages, images, candidates

    def encode(self, messages: List[Dict[str, Any]], images: List[Any]) -> Dict[str, Any]:
        """用 Qwen3-VL Processor 将对话消息与参考图编码为模型输入张量并搬到 ``self.device``。

        输入：
          messages (list[dict]): ``build_prompt`` 生成的 chat 消息（含 query、商品信息与图占位符）。
          images (list[PIL.Image]): 与消息中图像槽位一一对应的缩略图列表。

        返回：
          dict[str, Any]: 含 ``input_ids [1, P]``、``attention_mask [1, P]``、多模态视觉张量
          （``pixel_values [N_patches, D_patch]``、``image_grid_thw [N_img, 3]``）以及非张量字段 ``_prompt_text``。
        """
        import torch

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            **planner._qwen_thinking_kwargs(self.processor))
        kwargs: Dict[str, Any] = {"text": [text], "return_tensors": "pt"}
        if images:
            kwargs["images"] = images
        inputs = self.processor(**kwargs)
        inputs = {
            k: (v.to(self.device) if torch.is_tensor(v) else v)
            for k, v in inputs.items()
        }
        inputs["_prompt_text"] = text
        return inputs

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------
    def sample(self, case: Dict[str, Any], group_size: int = 4,
               temperature: float = 1.0, top_p: float = 0.95,
               seed: Optional[int] = None,
               batch_size: Optional[int] = None) -> Dict[str, Any]:
        """为单个 case 采样 ``G`` 条规划 completion，并记录采样分布下的逐 token ``old_logprobs``。

        流程：``build_prompt`` -> ``encode`` -> 按 ``batch_size`` 分块调用 ``_decode_batch``。
        每条样本使用独立的 ``seed + g`` 随机数生成器，因此相同 seed 下 ``batch_size=1`` 与
        ``batch_size=G`` 产出的 token 流完全一致（不受拼批大小影响）。

        参数：
          case (dict): 单个广告 case。
          group_size (int): GRPO 同组采样条数 ``G``。
          temperature / top_p: 温度缩放与 nucleus top-p 截断阈值。
          seed (int | None): 本 case 的随机种子基准。
          batch_size (int | None): 单次解码并发条数；``None`` 时回退 ``self.policy_batch``（``0`` 表示一次解整组 ``G`` 条）。

        返回：
          dict: ``{"case_id", "inputs", "prompt_len", "prompt_text", "candidates", "samples"}``。
        """
        messages, images, candidates = self.build_prompt(case)
        inputs = self.encode(messages, images)
        prompt_len = int(inputs["input_ids"].shape[1])
        self.eval()
        group_size = int(group_size)
        if batch_size is None:
            batch_size = self.policy_batch
        bs = int(batch_size) if batch_size else group_size
        bs = max(1, min(bs, group_size))
        # Plan g always uses the same per-plan seed regardless of batch size;
        # each row gets its own torch.Generator inside the decode loop.
        seeds: Optional[List[int]] = (
            None if seed is None else [int(seed) + g for g in range(group_size)])
        t_all = time.time()
        rows: List[Tuple[List[int], List[float]]] = []
        for start in range(0, group_size, bs):
            chunk = min(bs, group_size - start)
            chunk_seeds = None if seeds is None else seeds[start:start + chunk]
            rows.extend(self._decode_batch(inputs, chunk, chunk_seeds,
                                           temperature, top_p))
        total_secs = time.time() - t_all
        samples: List[Dict[str, Any]] = []
        for g, (comp_ids, logprobs) in enumerate(rows):
            text = self.processor.decode(comp_ids, skip_special_tokens=True)
            samples.append({
                "index": g,
                "text": text,
                "token_ids": comp_ids,
                "old_logprobs": logprobs,
                "gen_seconds": round(total_secs / max(1, len(rows)), 2),
            })
        return {
            "case_id": str(case.get("carousel_id")),
            "inputs": inputs,
            "prompt_len": prompt_len,
            "prompt_text": inputs.get("_prompt_text", ""),
            "candidates": candidates,
            "samples": samples,
        }

    def _expand_for_batch(self, inputs: Dict[str, Any], n: int):
        """Repeat every model input n times along its leading dimension.

        One case = one processor sample, so ``pixel_values`` (leading dim =
        patches) and ``image_grid_thw`` (leading dim = images) both belong to
        the same sample and simply repeat n times.
        """
        import torch

        out: Dict[str, Any] = {}
        for k, v in inputs.items():
            if k.startswith("_"):
                continue
            if torch.is_tensor(v) and v.dim() >= 1:
                rep = [n] + [1] * (v.dim() - 1)
                out[k] = v.repeat(*rep)
            else:
                out[k] = v
        return out

    def _decode_batch(self, inputs: Dict[str, Any], n: int,
                      seeds: Optional[Sequence[int]], temperature: float,
                      top_p: float) -> List[Tuple[List[int], List[float]]]:
        """对同一 prompt 复制 ``n`` 份执行带 KV-cache 的批量自回归解码，每步仅物化末位 logits。

        采样采用 ``logits / temperature`` -> top-p nucleus 过滤（至少保留 1 个最高概率 token）->
        ``log_softmax`` -> 逐行独立 ``torch.Generator`` 的 ``torch.multinomial`` 抽样。
        记录的 ``old_logprobs`` 取自过滤后的 ``log_softmax``（与 HF ``output_scores`` 口径一致）。
        """
        import torch

        model = self.model
        device = self.device
        model_kwargs = self._expand_for_batch(inputs, n)
        input_ids = model_kwargs.pop("input_ids")
        attn = model_kwargs.pop("attention_mask")
        P = int(input_ids.shape[1])

        gens: Optional[List[Any]] = None
        if seeds is not None:
            gens = []
            for s in seeds:
                g = torch.Generator(device=device)
                g.manual_seed(int(s) & 0x7FFFFFFFFFFFFFFF)
                gens.append(g)

        eos = self.processor.tokenizer.eos_token_id
        out_ids: List[List[int]] = [[] for _ in range(n)]
        out_lps: List[List[float]] = [[] for _ in range(n)]
        unfinished = torch.ones(n, dtype=torch.bool, device=device)
        cache_position = torch.arange(P, device=device)
        neg_inf = float("-inf")

        with torch.inference_mode():
            o = model(input_ids=input_ids, attention_mask=attn,
                      cache_position=cache_position, use_cache=True,
                      logits_to_keep=1, **model_kwargs)
            past = o.past_key_values
            logits = o.logits[:, -1, :].float()
            del o
            for step in range(self.max_new_tokens):
                scores = logits / float(temperature)
                if top_p is not None and float(top_p) < 1.0:
                    # Same nucleus math as HF TopPLogitsWarper (min_keep=1).
                    sl, si = torch.sort(scores, descending=False, dim=-1)
                    cum = sl.softmax(dim=-1).cumsum(dim=-1)
                    rm = cum <= (1.0 - float(top_p))
                    rm[..., -1:] = False
                    scores = scores.masked_fill(rm.scatter(1, si, rm), neg_inf)
                logp = torch.log_softmax(scores, dim=-1)
                probs = logp.exp()
                if gens is None:
                    tok = torch.multinomial(probs, num_samples=1).squeeze(1)
                else:
                    # Per-row generator: row i's stream is identical whether the
                    # row is decoded alone or alongside G-1 others.
                    tok = torch.cat([
                        torch.multinomial(probs[i], num_samples=1, generator=g)
                        for i, g in enumerate(gens)])
                tok_lp = logp.gather(1, tok[:, None]).squeeze(1)

                for i in range(n):
                    if bool(unfinished[i]):
                        out_ids[i].append(int(tok[i]))
                        out_lps[i].append(float(tok_lp[i]))
                        if eos is not None and int(tok[i]) == int(eos):
                            unfinished[i] = False
                if not bool(unfinished.any()) or step + 1 >= self.max_new_tokens:
                    break

                attn = torch.cat(
                    [attn, torch.ones(n, 1, dtype=attn.dtype, device=device)],
                    dim=1)
                cache_position = cache_position[-1:] + 1
                o = model(input_ids=tok[:, None], attention_mask=attn,
                          position_ids=None, past_key_values=past,
                          cache_position=cache_position, use_cache=True,
                          logits_to_keep=1)
                past = o.past_key_values
                logits = o.logits[:, -1, :].float()
                del o

        return list(zip(out_ids, out_lps))

    # ------------------------------------------------------------------
    # Differentiable scoring of a completion
    # ------------------------------------------------------------------
    def completion_logprobs(self, inputs: Dict[str, Any],
                            token_ids: Sequence[int]):
        """计算单条 completion 在当前策略参数下的逐 token 可微 ``log p(token_k | prompt, token_<k)``。

        形状链路：
          1) 拼接 ``[input_ids (1, P), comp (1, L)]`` -> ``[1, P+L]``，并保留多模态 ``pixel_values`` 等额外输入；
          2) 因果移位对齐：位置 ``P - 1 + k`` 的输出 logits 预测第 ``k`` 个 completion token，
             因此传 ``logits_to_keep = L + 1`` 只物化尾部 ``[1, L+1, V]`` 并切片前 ``L`` 位（避免构造
             ``[1, P+L, 151k]`` 巨型 logits 导致 OOM）；
          3) 在 float32 下做 ``log_softmax`` 并 ``gather`` 对应 ``token_ids``，返回 ``[L]`` 张量（带计算图梯度）。
        """
        import torch

        prompt_len = int(inputs["input_ids"].shape[1])
        comp = torch.tensor([list(token_ids)], dtype=torch.long, device=self.device)
        input_ids = torch.cat([inputs["input_ids"], comp], dim=1)
        attn = torch.cat(
            [inputs["attention_mask"], torch.ones_like(comp)], dim=1)
        extra = {k: v for k, v in inputs.items()
                 if k not in ("input_ids", "attention_mask")
                 and not k.startswith("_")}
        n = int(comp.shape[1])
        # Position prompt_len-1+k predicts completion token k, so only the
        # last n+1 positions are needed (the trailing one is unused).  This
        # turns a (1 x seq x 151k) logits tensor into (1 x n x 151k).
        keep = n + 1
        self.log_mem("logprob_forward", batch=1, prompt_len=prompt_len, maxlen=n)
        try:
            try:
                out = self.model(input_ids=input_ids, attention_mask=attn,
                                 use_cache=False, logits_to_keep=keep, **extra)
            except TypeError:
                out = self.model(input_ids=input_ids, attention_mask=attn,
                                 use_cache=False, **extra)
            logits = out.logits
            if int(logits.shape[1]) == keep:
                tail = logits[0, :n]
            else:  # model ignored logits_to_keep; slice the tail ourselves
                tail = logits[0, prompt_len - 1:prompt_len - 1 + n]
            del out, logits
            logp = torch.log_softmax(tail.float(), dim=-1)
            return logp.gather(1, comp[0].unsqueeze(1)).squeeze(1)
        except torch.OutOfMemoryError:
            pv = extra.get("pixel_values")
            self.log_mem("OOM single", batch=1, prompt_len=prompt_len, maxlen=n,
                         input_ids=tuple(input_ids.shape),
                         attn=tuple(attn.shape),
                         n_images=(int(pv.shape[0])
                                   if torch.is_tensor(pv) else 0))
            raise

    def completion_logprobs_batch(self, inputs: Dict[str, Any],
                                  token_ids_list: Sequence[Sequence[int]]):
        """在一次右 padding 的批量前向中计算同 prompt 下多条 completion 的逐 token 可微 logprob。

        形状链路与不变量：
          - 当 ``self.logprob_chunk > 0`` 且条数超过分块上限时，自动递归分块以控制显存峰值；
          - 组内 ``n`` 条不同长度的 completion 右侧 pad 到 ``maxlen``（``cmask`` 标明真实 token），
            ``prompt_ids`` 与视觉张量沿第 0 维 repeat ``n`` 份拼成 ``[n, P + maxlen]``；
          - 在因果注意力 + ``attention_mask`` 保护下，每个真实位置的前向 logits 与单条路径数值一致；
          - ``logits_to_keep = maxlen + 1`` 仅物化 ``[n, maxlen+1, V]`` 尾部，切片前 ``maxlen`` 位后在
            float32 下做 ``log_softmax``，再按各条真实长度 ``L_i`` 切出并 ``gather``，返回 ``list[Tensor([L_i])]``。
        """
        import torch

        seqs = [list(t) for t in token_ids_list]
        n = len(seqs)
        if n == 0:
            return []
        chunk = int(self.logprob_chunk or 0)
        if chunk > 0 and n > chunk:
            res: List[Any] = [None] * n
            for start in range(0, n, chunk):
                sub = self.completion_logprobs_batch(
                    inputs, seqs[start:start + chunk])
                for k, lp in enumerate(sub):
                    res[start + k] = lp
            return res
        prompt_ids = inputs["input_ids"]
        prompt_attn = inputs["attention_mask"]
        prompt_len = int(prompt_ids.shape[1])
        maxlen = max(1, max((len(t) for t in seqs), default=0))
        pad_id = (self.processor.tokenizer.pad_token_id
                  or self.processor.tokenizer.eos_token_id or 0)

        comp = torch.full((n, maxlen), int(pad_id), dtype=prompt_ids.dtype,
                          device=self.device)
        cmask = torch.zeros((n, maxlen), dtype=prompt_attn.dtype,
                            device=self.device)
        for i, t in enumerate(seqs):
            if not t:
                continue
            comp[i, :len(t)] = torch.tensor(t, dtype=prompt_ids.dtype,
                                            device=self.device)
            cmask[i, :len(t)] = 1
        input_ids = torch.cat([prompt_ids.repeat(n, 1), comp], dim=1)
        attn = torch.cat([prompt_attn.repeat(n, 1), cmask], dim=1)
        extra = {
            k: (v.repeat(n, *([1] * (v.dim() - 1))) if torch.is_tensor(v) else v)
            for k, v in inputs.items()
            if k not in ("input_ids", "attention_mask") and not k.startswith("_")
        }
        # Position prompt_len-1+k predicts completion token k, so keep the
        # last maxlen+1 positions and drop the one past the completions.
        self.log_mem("logprob_batch_forward", batch=n, prompt_len=prompt_len,
                     maxlen=maxlen)
        try:
            try:
                out = self.model(input_ids=input_ids, attention_mask=attn,
                                 use_cache=False, logits_to_keep=maxlen + 1,
                                 **extra)
            except TypeError:
                out = self.model(input_ids=input_ids, attention_mask=attn,
                                 use_cache=False, **extra)
            logits = out.logits
            if int(logits.shape[1]) == maxlen + 1:
                tail = logits[:, :maxlen]
            else:  # model ignored logits_to_keep; slice the prompt tail ourselves
                tail = logits[:, prompt_len - 1:prompt_len - 1 + maxlen]
            del out, logits
            logp = torch.log_softmax(tail.float(), dim=-1)
        except torch.OutOfMemoryError:
            self.log_mem("OOM batch", batch=n, prompt_len=prompt_len,
                         maxlen=maxlen, input_ids=tuple(input_ids.shape),
                         attn=tuple(attn.shape))
            raise

        res = []
        for i, t in enumerate(seqs):
            L = len(t)
            if L == 0:
                res.append(logp.new_zeros((0,)))
                continue
            res.append(logp[i, :L].gather(
                1, comp[i, :L].unsqueeze(1)).squeeze(1))
        return res

    def ref_completion_logprobs(self, inputs: Dict[str, Any],
                                token_ids: Sequence[int]):
        """计算单条 completion 在参考策略（REF，即冻结基座）下的逐 token logprob（无梯度）。

        通过 ``self.eval()`` + ``torch.no_grad()`` + ``self.model.disable_adapter()`` 临时屏蔽 LoRA 旁路，
        直接复用内存中的同一份冻结基座权重（无需额外加载第二份 8B 模型），退出 ``finally`` 时恢复原 train/eval 状态。
        """
        import torch

        was_training = bool(self.model.training)
        self.eval()
        try:
            with torch.no_grad():
                with self.model.disable_adapter():
                    return self.completion_logprobs(inputs, token_ids).detach()
        finally:
            if was_training:
                self.train()

    def ref_completion_logprobs_batch(self, inputs: Dict[str, Any],
                                      token_ids_list: Sequence[Sequence[int]]):
        """批量计算多条 completion 在参考策略（REF，LoRA 关闭的冻结基座）下的逐 token logprob（无梯度）。

        与 ``ref_completion_logprobs`` 相同，通过 ``disable_adapter()`` 共享冻结基座权重并在结束后恢复模式。
        """
        import torch

        was_training = bool(self.model.training)
        self.eval()
        try:
            with torch.no_grad():
                with self.model.disable_adapter():
                    return [lp.detach() for lp in self.completion_logprobs_batch(
                        inputs, token_ids_list)]
        finally:
            if was_training:
                self.train()