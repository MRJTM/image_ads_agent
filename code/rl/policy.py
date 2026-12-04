#!/usr/bin/env python3
"""Qwen3-VL-8B + LoRA policy wrapper used by the GRPO loop.

Only the LLM linear layers get LoRA adapters (the visual tower stays frozen by
default).  Prompt construction deliberately reuses code/agent/planner.py so the
training distribution matches the inference pipeline; the reference images are
fed to the processor as real multimodal input.

Public surface:
  find_qwen_dir()                 -> local snapshot dir
  Policy(...)                     -> load model + adapters
    .build_prompt(case)           -> (messages, images, candidates)
    .encode(messages, images)     -> processor tensors + prompt text
    .sample(case, G, ...)         -> G completions with token logprobs
    .completion_logprobs(inputs, token_ids) -> differentiable per-token logp
    .lora_norm()                  -> global L2 norm of LoRA parameters
    .save_adapter(path)           -> save only the adapter
"""
from __future__ import annotations

import glob
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AGENT_DIR = os.path.join(REPO_ROOT, "code", "agent")
for _p in (REPO_ROOT, AGENT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import planner  # noqa: E402  (repo code/agent)

DEFAULT_QWEN_CACHE = "/mnt/bn/genai-global-apply-ml/zhijie/hf_cache"
QWEN_SNAPSHOT_GLOB = "hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/*"
LORA_TARGET_SUFFIXES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)


def find_qwen_dir() -> str:
    """Locate the local Qwen3-VL-8B-Instruct snapshot without touching the network."""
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
    """Full module names of the LLM's linear projections (not the visual tower)."""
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


class Policy:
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
        return [p for p in self.model.parameters() if p.requires_grad]

    def lora_norm(self) -> float:
        import torch
        total = 0.0
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                if "lora_" in name:
                    total += float(p.detach().float().pow(2).sum().item())
        return total ** 0.5

    def adapter_fingerprint(self) -> str:
        """sha256 over every LoRA tensor (name + bytes).

        P1-4: ranks that started from the same ``RL_LORA_INIT_SEED`` must print
        the same hash; ``multinode.log_adapter_fingerprint`` aborts a run whose
        ranks were initialised differently.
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
        """Train mode for the checkpointed text stack, LoRA dropout included.

        The whole base model must be in train mode for gradient checkpointing
        to arm; the frozen vision tower is switched back to eval afterwards.
        """
        self.model.train()
        visual = self._visual_module()
        if visual is not None:
            visual.eval()
        self._set_grad_checkpointing(True)

    def eval(self) -> None:
        self.model.eval()
        self._set_grad_checkpointing(False)

    def log_mem(self, tag: str, **extra: Any) -> None:
        """Print allocator state for the policy card (best effort)."""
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
        """messages + PIL images + candidate list for one case."""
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
        """Draw G completions for one case and recover per-token logprobs.

        ``batch_size`` (or the instance's ``policy_batch``) controls how many
        plans share one decode loop; ``1`` reproduces the old serial path while
        still using the unified per-plan RNG, so a fixed seed yields the same
        token stream for any batch size.

        Returns dict with ``inputs`` (processor tensors), ``samples`` (list),
        ``prompt_len`` and ``prompt_text``.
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
        """Autoregressive decode of n rows with one batched forward per token.

        Sampling is temperature + top-p, then categorical draw via Gumbel-max.
        Each row owns a ``torch.Generator`` seeded with its (case, plan) seed,
        so row g consumes exactly the same random draws whether it is decoded
        alone or as part of a row batch.  ``old_logprobs`` are the log-softmax
        of the *post-filter* scores, matching HF's ``output_scores``.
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
        """Per-token log p(token) under the current parameters (with grad)."""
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
        """Per-token log p for several completions in ONE padded forward.

        Completions share the same prompt, so they are right-padded to the
        longest one; causal masking + the attention mask keep every real
        token's logits identical to the single-sequence path.  ``logit_to_keep``
        only materialises the completion tail of the logits tensor.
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
        """Per-token log p(token) under the frozen base model (LoRA disabled)."""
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
        """Batched per-token log p under the frozen base model (LoRA disabled)."""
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