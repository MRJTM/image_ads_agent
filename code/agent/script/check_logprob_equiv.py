#!/usr/bin/env python3
"""CPU-only equivalence + gradient-checkpointing check for policy.py.

Builds a *tiny* Qwen3-VL (random weights, shrunk config) and compares

  * the new ``completion_logprobs`` (logits_to_keep=n+1) against the old
    full-logits implementation, and
  * ``completion_logprobs_batch`` against per-completion scoring,

then checks that gradient checkpointing produces the same gradients as the
plain path and that it is only armed while the model is in train mode.

Run:  python code/agent/script/check_logprob_equiv.py
"""
from __future__ import annotations

import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

from code.agent.model import planner_policy as policy_mod

CFG_PATH = os.path.join(
    REPO_ROOT, "tmp", "models", "SD", "Qwen3-VL-8B-Instruct", "config.json")


def tiny_model() -> "Qwen3VLForConditionalGeneration":
    with open(CFG_PATH, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["text_config"].update({
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 128,
        "vocab_size": 512,
        "max_position_embeddings": 4096,
    })
    cfg["vision_config"].update({
        "depth": 1,
        "hidden_size": 32,
        "num_heads": 4,
        "intermediate_size": 64,
        "out_hidden_size": 64,
        "deepstack_visual_indexes": [0],
    })
    model = Qwen3VLForConditionalGeneration(Qwen3VLConfig(**cfg))
    model.to(torch.float32)
    return model


def reference_logprobs(model, inputs, token_ids):
    """The pre-change implementation: full-sequence logits, then slice."""
    prompt_len = int(inputs["input_ids"].shape[1])
    comp = torch.tensor([list(token_ids)], dtype=torch.long)
    input_ids = torch.cat([inputs["input_ids"], comp], dim=1)
    attn = torch.cat([inputs["attention_mask"], torch.ones_like(comp)], dim=1)
    out = model(input_ids=input_ids, attention_mask=attn, use_cache=False)
    n = comp.shape[1]
    logits = out.logits[0, prompt_len - 1:prompt_len - 1 + n].float()
    logp = torch.log_softmax(logits, dim=-1)
    return logp.gather(1, comp[0].unsqueeze(1)).squeeze(1)


def make_policy():
    torch.manual_seed(0)
    model = tiny_model()
    p = policy_mod.PlannerPolicy(load=False, device="cpu", grad_checkpointing=True)
    cfg = LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0, bias="none",
        target_modules=policy_mod.lora_target_modules(model),
        task_type="CAUSAL_LM",
    )
    p.model = get_peft_model(model, cfg)
    p.processor = types.SimpleNamespace(
        tokenizer=types.SimpleNamespace(pad_token_id=0, eos_token_id=0))
    p._enable_grad_checkpointing()
    p.eval()
    return p


def check_flags(p) -> None:
    base = p._base_model()
    dec = base.model.language_model.layers[0]
    p.train()
    assert dec.gradient_checkpointing and dec.training, "gc not armed in train()"
    p.eval()
    assert not dec.gradient_checkpointing, "gc still armed in eval()"
    print("[equiv] train/eval toggles gradient_checkpointing OK")


def count_checkpoints(p):
    """Wrap every decoder layer's checkpoint func to count invocations."""
    base = p._base_model()
    counter = {"n": 0}
    for layer in base.model.language_model.layers:
        orig = layer._gradient_checkpointing_func

        def wrapped(*a, __orig=orig, **kw):
            counter["n"] += 1
            return __orig(*a, **kw)

        layer._gradient_checkpointing_func = wrapped
    return counter


def grads_of(p):
    return [q.grad.detach().clone() if q.grad is not None else None
            for q in p.trainable_parameters()]


def main() -> int:
    torch.manual_seed(7)
    P, maxn = 23, 9
    ids = torch.randint(3, 500, (1, P))
    inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    seqs = [
        torch.randint(3, 500, (5,)).tolist(),
        torch.randint(3, 500, (9,)).tolist(),
        torch.randint(3, 500, (3,)).tolist(),
        torch.randint(3, 500, (7,)).tolist(),
    ]
    assert max(len(s) for s in seqs) == maxn

    p = make_policy()
    check_flags(p)

    # ---- 1. single-completion equivalence ---------------------------------
    p.eval()
    worst = 0.0
    for s in seqs:
        ref = reference_logprobs(p.model, inputs, s)
        got = p.completion_logprobs(inputs, s)
        d = float((ref - got.detach()).abs().max())
        worst = max(worst, d)
    print(f"[equiv] completion_logprobs vs old full-logits: max|diff|={worst:.3e}")

    # ---- 2. batched path equivalence -------------------------------------
    p.eval()
    got_batch = p.completion_logprobs_batch(inputs, seqs)
    worst_b = 0.0
    for s, gb in zip(seqs, got_batch):
        ref = reference_logprobs(p.model, inputs, s)
        worst_b = max(worst_b, float((ref - gb.detach()).abs().max()))
    print(f"[equiv] completion_logprobs_batch vs single: max|diff|={worst_b:.3e}")

    # ---- 3. gradient checkpointing == plain backward ----------------------
    def one_train_step(gc: bool):
        p.model.zero_grad(set_to_none=True)
        p._set_grad_checkpointing(False)   # clear stale flags first
        p.grad_checkpointing = gc
        p.train()
        counter = count_checkpoints(p) if gc else None
        lps = p.completion_logprobs_batch(inputs, seqs)
        loss = sum(-lp.sum() for lp in lps)
        loss.backward()
        return grads_of(p), (counter["n"] if counter else 0)

    g_off, n_off = one_train_step(False)
    g_on, n_on = one_train_step(True)
    worst_g = 0.0
    for a, b in zip(g_off, g_on):
        if a is None or b is None:
            continue
        worst_g = max(worst_g, float((a - b).abs().max()))
    print(f"[equiv] grad-ckpt on vs off: checkpoint calls={n_on} "
          f"(eval calls={n_off}) max|grad diff|={worst_g:.3e}")

    # ---- 4. checkpointing really fires on GPU-shaped input ----------------
    p.eval()
    p._set_grad_checkpointing(False)
    c_eval = count_checkpoints(p)
    p.completion_logprobs(inputs, seqs[0]).sum().backward()
    print(f"[equiv] eval-mode checkpoint calls={c_eval['n']} (expect 0)")

    ok = (worst < 1e-5 and worst_b < 1e-5 and worst_g < 1e-5
          and n_on > 0 and c_eval["n"] == 0)
    print("[equiv] RESULT", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())