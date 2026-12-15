"""Inference backends for badcase evaluation.

Three interchangeable backends:
  * deepseek  - DeepSeek flash through the ToAPIs OpenAI-compatible gateway
  * gemini    - Gemini 3.6 flash through the same gateway (used as judge)
  * qwen      - self-deployed Qwen3.8-27B (transformers, local GPU)

All backends receive the same rubric prompt and return parsed badcase output.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from typing import Any

import requests
from PIL import Image

from code.reward.badcase.inference.rubric import (
    PER_IMAGE_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_per_image_user_prompt,
    build_user_prompt,
    parse_model_output,
    parse_per_image_output,
)

DEFAULT_BASE_URL = os.environ.get("TOAPIS_API_BASE", "https://toapis.cn/v1")
DEFAULT_API_KEY = os.environ.get("TOAPIS_API_KEY", "")

DEFAULT_MODELS = {
    "deepseek": os.environ.get("BADCASE_DEEPSEEK_MODEL", "deepseek-flash"),
    "gemini": os.environ.get("BADCASE_GEMINI_MODEL", "gemini-3.6-flash"),
}


class ModelOutputError(ValueError):
    """Parse failure that keeps the raw model text for post-mortem logging."""

    def __init__(
        self,
        message: str,
        *,
        raw_text: str = "",
        finish_reason: str | None = None,
        hit_max_tokens: bool | None = None,
    ):
        super().__init__(message)
        self.raw_text = raw_text
        self.finish_reason = finish_reason
        self.hit_max_tokens = hit_max_tokens


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def load_image(path: str, max_edge: int = 1280) -> Image.Image:
    img = Image.open(path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    if max_edge and max(w, h) > max_edge:
        scale = max_edge / float(max(w, h))
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    return img


def image_to_data_url(img: Image.Image, quality: int = 85) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


# ---------------------------------------------------------------------------
# Shared sample -> messages
# ---------------------------------------------------------------------------

def build_messages(
    sample: dict[str, Any],
    *,
    image_format: str = "image_url",
    max_edge: int = 1280,
    quality: int = 85,
) -> list[dict[str, Any]]:
    """Build an interleaved [reference images][candidate image] message.

    image_format="image_url" -> OpenAI/ToAPIs content parts with data URLs.
    image_format="pil"       -> transformers/Qwen chat template content parts.
    """
    product = sample.get("product") or {}
    meta = sample.get("meta") or {}
    refs: list[str] = sample.get("ref_images") or []
    cand: str = sample["candidate_image"]

    user_text = build_user_prompt(
        product,
        title=meta.get("title"),
        query=meta.get("query"),
        prompt=meta.get("prompt"),
        overlay_text=meta.get("overlay_text"),
        ref_quality=meta.get("ref_quality"),
        n_ref_images=len(refs),
    )

    content: list[dict[str, Any]] = []
    content.append({"type": "text", "text": user_text})
    for i, p in enumerate(refs, 1):
        content.append({"type": "text", "text": f"[REFERENCE IMAGE {i}]"})
        if image_format == "pil":
            content.append({"type": "image", "image": load_image(p, max_edge)})
        else:
            content.append({
                "type": "image_url",
                "image_url": {"url": image_to_data_url(load_image(p, max_edge), quality)},
            })
    content.append({"type": "text", "text": "[CANDIDATE IMAGE (generated, to audit)]"})
    if image_format == "pil":
        content.append({"type": "image", "image": load_image(cand, max_edge)})
    else:
        content.append({
            "type": "image_url",
            "image_url": {"url": image_to_data_url(load_image(cand, max_edge), quality)},
        })

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def build_per_image_messages(
    sample: dict[str, Any],
    *,
    image_format: str = "image_url",
    max_edge: int = 1280,
    quality: int = 85,
) -> list[dict[str, Any]]:
    """Build a [references][img1][img2]... message for the per-image judge.

    ``sample`` keys:
      product           : landing-page facts dict
      meta              : title / query / overlay_text / ref_quality
      ref_images        : list of reference image paths
      candidate_images  : list of generated image paths, ordered img1,img2,...
      candidate_keys    : optional labels (default img1..imgN)
      candidate_prompts : optional {imgN: prompt} or aligned list (context only)
    """
    product = sample.get("product") or {}
    meta = sample.get("meta") or {}
    refs: list[str] = sample.get("ref_images") or []
    cands: list[str] = sample.get("candidate_images") or []
    if not cands and sample.get("candidate_image"):
        cands = [sample["candidate_image"]]
    keys = list(sample.get("candidate_keys") or [f"img{i}" for i in range(1, len(cands) + 1)])
    if len(keys) != len(cands):
        keys = [f"img{i}" for i in range(1, len(cands) + 1)]

    user_text = build_per_image_user_prompt(
        product,
        title=meta.get("title"),
        query=meta.get("query"),
        candidate_keys=keys,
        candidate_prompts=sample.get("candidate_prompts"),
        overlay_text=meta.get("overlay_text"),
        ref_quality=meta.get("ref_quality"),
        n_ref_images=len(refs),
    )

    content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    for i, p in enumerate(refs, 1):
        content.append({"type": "text", "text": f"[REFERENCE IMAGE R{i}]"})
        if image_format == "pil":
            content.append({"type": "image", "image": load_image(p, max_edge)})
        else:
            content.append({
                "type": "image_url",
                "image_url": {"url": image_to_data_url(load_image(p, max_edge), quality)},
            })
    for key, p in zip(keys, cands):
        content.append({"type": "text", "text": f"[CANDIDATE IMAGE {key}]"})
        if image_format == "pil":
            content.append({"type": "image", "image": load_image(p, max_edge)})
        else:
            content.append({
                "type": "image_url",
                "image_url": {"url": image_to_data_url(load_image(p, max_edge), quality)},
            })

    return [
        {"role": "system", "content": PER_IMAGE_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict):
                parts.append(p.get("text") or p.get("content") or "")
        return "\n".join(x for x in parts if x)
    return str(content or "")


# ---------------------------------------------------------------------------
# API backend
# ---------------------------------------------------------------------------

class APIBackend:
    def __init__(
        self,
        name: str,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        max_tokens: int = 2500,
        timeout: int = 240,
        retries: int = 4,
        use_response_format: bool = False,
        image_max_edge: int = 1280,
        extra_payload: dict[str, Any] | None = None,
    ):
        self.name = name
        self.model = model or DEFAULT_MODELS[name]
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.api_key = api_key or DEFAULT_API_KEY
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retries = retries
        self.use_response_format = use_response_format
        self.image_max_edge = image_max_edge
        self.extra_payload = extra_payload or {}
        if not self.api_key:
            raise RuntimeError("TOAPIS_API_KEY is not set")

    def _chat(
        self,
        messages: list[dict[str, Any]],
        extra_payload: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any], str | None]:
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                body: dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0.0,
                    "max_tokens": self.max_tokens,
                }
                if self.use_response_format:
                    body["response_format"] = {"type": "json_object"}
                payload = dict(self.extra_payload)
                if extra_payload:
                    payload.update(extra_payload)
                if payload:
                    body.update(payload)
                r = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=body,
                    timeout=self.timeout,
                )
                if r.status_code == 429:
                    time.sleep(float(r.headers.get("Retry-After") or 8))
                    continue
                if r.status_code >= 500:
                    last = RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                    time.sleep(3 * (attempt + 1))
                    continue
                r.raise_for_status()
                data = r.json()
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                text = _content_to_text(msg.get("content"))
                if not text.strip():
                    text = _content_to_text(msg.get("reasoning_content"))
                usage = data.get("usage") or {}
                return text, usage, choice.get("finish_reason")
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"{self.name} chat failed after {self.retries} tries: {last}")

    def evaluate(self, sample: dict[str, Any]) -> dict[str, Any]:
        messages = build_messages(sample, image_format="image_url", max_edge=self.image_max_edge)
        text, usage, finish = self._chat(messages)
        try:
            parsed = parse_model_output(text)
        except ValueError:
            # Reasoning models occasionally spend the whole budget on hidden
            # reasoning and return empty/truncated content.  Retry once with
            # thinking disabled (DeepSeek) or a stricter reminder (Gemini).
            if self.name == "deepseek":
                text, usage, finish = self._chat(
                    messages,
                    extra_payload={"effort": "low", "thinking": {"type": "disabled"}},
                )
            else:
                retry_messages = messages + [{
                    "role": "user",
                    "content": "Your previous answer was not valid JSON. Return ONLY the JSON object now.",
                }]
                text, usage, finish = self._chat(retry_messages)
            try:
                parsed = parse_model_output(text)
            except ValueError as e:
                raise ModelOutputError(
                    str(e), raw_text=text, finish_reason=finish
                ) from e
        parsed["raw_text"] = text
        parsed["usage"] = usage
        parsed["finish_reason"] = finish
        return parsed


# ---------------------------------------------------------------------------
# Local Qwen3.8-27B backend
# ---------------------------------------------------------------------------

def _torch_causal_conv1d_fn(torch, x, weight, bias=None, activation=None, seq_idx=None):
    # x: (B, D, T), weight: (D, K) depthwise; one call for the prefill.
    y = torch.nn.functional.conv1d(
        x, weight.unsqueeze(1), bias,
        padding=weight.shape[-1] - 1, groups=x.shape[1],
    )
    y = y[..., : x.shape[-1]]
    if activation in ("silu", "swish"):
        y = torch.nn.functional.silu(y)
    return y


def _torch_causal_conv1d_update(torch, hidden_states, conv_state, weight, bias=None, activation=None):
    """Fast single-token depthwise causal conv (avoids grouped nn.Conv1d)."""
    _, d, t = hidden_states.shape
    k = weight.shape[-1]
    state_len = conv_state.shape[-1]
    new = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
    conv_state.copy_(new[:, :, -state_len:])
    # Must match F.conv1d(cat(state, x), w): out[j] = sum_i w[i] * new[j + i].
    # The old k-1-i slice walked the kernel backwards, corrupting every decode
    # step (the model degraded into "watch watch watch ..." repetitions).
    out = None
    for i in range(k):
        term = weight[:, i].view(1, d, 1) * new[:, :, i: i + t]
        out = term if out is None else out + term
    if bias is not None:
        out = out + bias.view(1, d, 1)
    if activation in ("silu", "swish"):
        out = torch.nn.functional.silu(out)
    return out.to(hidden_states.dtype)


def _enable_qwen_fast_path(torch) -> bool:
    """Use fla kernels for gated delta rule with a torch fallback for conv1d.

    transformers 5.3 gates the whole fast path on causal-conv1d as well.  The
    conv is cheap; we provide a torch depthwise-conv implementation so the
    expensive gated-delta-rule calls can still use fla's Triton kernels.
    """
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as m
    except Exception:  # noqa: BLE001
        return False
    if getattr(m, "chunk_gated_delta_rule", None) is None:
        return False
    if getattr(m, "causal_conv1d_fn", None) is None:
        m.causal_conv1d_fn = lambda x, weight, bias=None, activation=None, seq_idx=None: _torch_causal_conv1d_fn(
            torch, x, weight, bias, activation, seq_idx
        )
        m.causal_conv1d_update = lambda hidden_states, conv_state, weight, bias=None, activation=None: _torch_causal_conv1d_update(
            torch, hidden_states, conv_state, weight, bias, activation
        )
        m.is_fast_path_available = True
    print("[qwen] enabled fla gated-delta-rule kernels (torch conv1d fallback)", flush=True)
    return True


def _patch_qwen_conv_modules(model, torch) -> int:
    """Ensure every gated-delta-net layer uses the fast conv implementations."""
    n = 0
    for mod in model.modules():
        if hasattr(mod, "causal_conv1d_fn"):
            mod.causal_conv1d_fn = lambda x, weight, bias=None, activation=None, seq_idx=None: _torch_causal_conv1d_fn(
                torch, x, weight, bias, activation, seq_idx
            )
            mod.causal_conv1d_update = lambda hidden_states, conv_state, weight, bias=None, activation=None: _torch_causal_conv1d_update(
                torch, hidden_states, conv_state, weight, bias, activation
            )
            n += 1
    return n


def _use_qwen_reference_kernels(model) -> int:
    """Force transformers' pure-torch linear-attention kernels.

    The fla gated-delta-rule kernels installed in this env degenerate on
    Qwen3.8-27B (output collapses into ``watch watch watch ...``) on the H100
    stack, while the reference torch implementation emits clean JSON.  Keep
    the fla path behind QWEN_FAST_PATH=1 for A/B only.
    """
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    n = 0
    for mod in model.modules():
        if mod.__class__.__name__ == "Qwen3_5GatedDeltaNet":
            mod.causal_conv1d_fn = None  # forward falls back to F.silu(self.conv1d(...))
            mod.causal_conv1d_update = m.torch_causal_conv1d_update
            mod.chunk_gated_delta_rule = m.torch_chunk_gated_delta_rule
            mod.recurrent_gated_delta_rule = m.torch_recurrent_gated_delta_rule
            n += 1
    return n


class QwenBackend:
    """Self-deployed Qwen3.8-27B (native vision-language model).

    Requires transformers>=5.3 (Qwen3_5ForConditionalGeneration) and enough GPU
    memory for a bf16 27B model (~54 GB).  On the workspace H100 this fits.
    """

    def __init__(
        self,
        model_path: str | None = None,
        max_new_tokens: int = 1200,
        image_max_edge: int = 1280,
        attn_implementation: str | None = None,
        thinking: str = "off",
        device: str = "cuda:0",
    ):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        # AutoModelForImageTextToText dispatches both Qwen3.5 (27B) and
        # Qwen3-VL (8B), so the same backend can run either checkpoint.
        model_cls = AutoModelForImageTextToText
        self.torch = torch
        # QWEN_FAST_PATH=1 restores the fla kernels (A/B only): they are known
        # to collapse 27B generation into repetitions on this driver stack.
        self.fast_path = os.environ.get("QWEN_FAST_PATH", "0") == "1"
        if self.fast_path:
            _enable_qwen_fast_path(torch)
        self.name = "qwen"
        self.model_path = model_path or os.environ.get(
            "BADCASE_QWEN_MODEL",
            "/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/models/Qwen/Qwen3.8-27B",
        )
        self.model_name = self.model_path
        self.max_new_tokens = max_new_tokens
        self.image_max_edge = image_max_edge
        self.thinking = thinking
        self.device = device

        attn = attn_implementation or os.environ.get("QWEN_ATTN_IMPL", "sdpa")
        print(f"[qwen] loading processor from {self.model_path}", flush=True)
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        if hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer.padding_side = "left"
        print(f"[qwen] loading model (bf16, attn={attn}) ...", flush=True)
        t0 = time.time()

        def _load(attn_impl: str):
            # Load on CPU first, then move the whole model to the GPU.  Using
            # device_map + low_cpu_mem_usage on this transformers build hangs
            # in from_pretrained after allocating GPU memory, so avoid it.
            model = model_cls.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                attn_implementation=attn_impl,
            )
            model.to(device)
            return model

        try:
            self.model = _load(attn)
        except Exception as e:  # noqa: BLE001
            if attn != "sdpa":
                print(f"[qwen] {attn} failed ({e}); falling back to sdpa", flush=True)
                self.model = _load("sdpa")
            else:
                raise
        if self.fast_path:
            n_patched = _patch_qwen_conv_modules(self.model, torch)
            print(
                f"[qwen] loaded in {time.time() - t0:.1f}s; "
                f"FLA fast path, patched {n_patched} conv layers",
                flush=True,
            )
        else:
            n_patched = _use_qwen_reference_kernels(self.model)
            print(
                f"[qwen] loaded in {time.time() - t0:.1f}s; "
                f"torch reference kernels on {n_patched} gated-delta layers",
                flush=True,
            )
            if n_patched == 0 and getattr(self.model.config, "model_type", "") == "qwen3_5":
                print(
                    "[qwen] WARNING: no Qwen3_5GatedDeltaNet layers matched; "
                    "fla kernels may still be active",
                    flush=True,
                )
        self.model.eval()

    def _template_kwargs(self) -> dict[str, Any]:
        if self.thinking == "off":
            return {"enable_thinking": False}
        if self.thinking in {"low", "medium", "xhigh"}:
            return {"enable_thinking": True, "reasoning_effort": self.thinking}
        return {"enable_thinking": False}

    def _generate_text(self, messages: list[dict[str, Any]]) -> tuple[str, int]:
        """Run one chat-template generation. Returns (text, n_new_tokens)."""
        torch = self.torch
        # Collect PIL images in the same order they appear in the message.
        images = []
        for part in messages[1]["content"]:
            if part.get("type") == "image" and part.get("image") is not None:
                images.append(part["image"])

        try:
            prompt = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **self._template_kwargs(),
            )
        except (TypeError, ValueError):
            # Some Qwen3-VL chat templates do not accept thinking kwargs.
            prompt = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        inputs = self.processor(
            text=[prompt],
            images=images or None,
            return_tensors="pt",
            padding=True,
        )
        inputs = {
            k: (v.to(self.device) if torch.is_tensor(v) else v)
            for k, v in inputs.items()
        }
        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
        new_tokens = out[:, inputs["input_ids"].shape[1]:]
        text = self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
        return text, int(new_tokens.shape[1])

    def evaluate(self, sample: dict[str, Any]) -> dict[str, Any]:
        messages = build_messages(
            sample, image_format="pil", max_edge=self.image_max_edge
        )
        text, n_new = self._generate_text(messages)
        try:
            parsed = parse_model_output(text)
        except ValueError as e:
            raise ModelOutputError(
                str(e),
                raw_text=text,
                hit_max_tokens=n_new >= self.max_new_tokens,
            ) from e
        parsed["raw_text"] = text
        parsed["usage"] = {}
        return parsed

    def evaluate_per_image(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Audit 1-N generated images in one request, with per-image defects.

        ``sample`` must carry ``candidate_images`` (ordered img1, img2, ...).
        Returns the contract-shaped fields plus rule-audit extras.
        """
        messages = build_per_image_messages(
            sample, image_format="pil", max_edge=self.image_max_edge
        )
        n_images = len(sample.get("candidate_images") or [])
        text, n_new = self._generate_text(messages)
        try:
            parsed = parse_per_image_output(text, n_images=n_images)
        except ValueError as e:
            raise ModelOutputError(
                str(e),
                raw_text=text,
                hit_max_tokens=n_new >= self.max_new_tokens,
            ) from e
        parsed["raw_text"] = text
        parsed["usage"] = {}
        parsed["finish_reason"] = None
        return parsed


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_backend(name: str, **kwargs: Any):
    name = name.lower()
    if name in {"deepseek", "gemini"}:
        if name == "deepseek":
            kwargs.setdefault("max_tokens", 5000)
            kwargs.setdefault("extra_payload", {
                "effort": os.environ.get("BADCASE_DEEPSEEK_EFFORT", "low"),
            })
            return APIBackend(name, use_response_format=True, **kwargs)
        return APIBackend(name, use_response_format=False, **kwargs)
    if name in {"qwen", "qwen3.8-27b", "qwen3_8"}:
        return QwenBackend(**kwargs)
    raise ValueError(f"unknown backend: {name}")
