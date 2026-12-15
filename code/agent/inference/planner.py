#!/usr/bin/env python3
"""Planning agent: case (url_parse + query) -> 1~3 image prompts + reference ids.

Calls an OpenAI-compatible relay (TOAPIS_API_BASE / TOAPIS_API_KEY) and returns
the JSON contract used by run_baseline:

    {"plan": "...", "imgs": {"img1": {"prompt": "...", "ref": ["R0"]}, ...}}

The system prompt embeds the prompt norms from
/home/tiger/.hermes/cache/scratch/agent_baseline_CONTRACT.md.  Output parsing is
deliberately tolerant (fences / prose around the object), then validated:
1~3 images, consecutive img1..imgN keys, every ref id in the injected candidate
set.  On persistent failure it degrades to a template (one generic image per
candidate reference) and sets ``degraded: true``.

Two backends (``--planner-backend``):
- ``api`` (default): OpenAI-compatible relay (TOAPIS_API_BASE / TOAPIS_API_KEY).
- ``qwen3vl``: local Qwen3-VL-8B-Instruct (bf16, one GPU).  Candidate reference
  images are attached as thumbnails so the VLM can actually look at them; the
  same output contract, validation, retry and template fallback are reused.

CLI (CPU-only smoke test):
  python3 -m code.agent.inference.planner --limit 3 --out /tmp/agent_plans
  python3 -m code.agent.inference.planner --planner-backend qwen3vl --limit 3 \\
      --out /tmp/plans_vl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DEFAULT_CASES = os.path.join(
    REPO_ROOT, "tmp/output/20261111_045200_image_gen_baseline_flux-gemini/cases.json"
)
DEFAULT_BASE = os.environ.get("TOAPIS_API_BASE", "https://toapis.cn/v1")
DEFAULT_MODEL = os.environ.get("AGENT_MODEL", "gemini-3.6-flash")
FALLBACK_MODEL = os.environ.get("AGENT_FALLBACK_MODEL", "deepseek-flash")
MAX_REFS = 3  # contract: at most 3 generated images, so 3 candidates is enough
# B1 Fix #5: cap a plan at 2 images by default.  Fewer renders per plan means a
# cheaper FLUX wave and a tighter carousel to score; PLAN_MAX_IMGS=3 restores
# the old 3-image contract without a code change.
MAX_IMGS = max(1, int(os.environ.get("PLAN_MAX_IMGS", "2") or 2))

# Local Qwen3-VL backend defaults (task T5).
PLANNER_BACKENDS = ("api", "qwen3vl")
DEFAULT_PLANNER_MODEL_DIR = os.environ.get(
    "PLANNER_MODEL_DIR", "/mnt/local/localcache00/qwen3vl8b")
DEFAULT_PLANNER_DEVICE = os.environ.get("PLANNER_DEVICE", "cuda:0")
VL_MAX_IMAGES = 4          # attach at most 4 candidate thumbnails
VL_THUMB_LONG_SIDE = 768   # thumbnails: long side <= 768, keep aspect ratio
VL_MAX_NEW_TOKENS = 1600
VL_TEMPERATURE = 0.3

SYSTEM_PROMPT = """\
You are a senior creative director for TikTok feed ads. For each case you get a \
landing page URL, the user search query, structured product facts, and a set of \
candidate reference images (ids R0..Rn, each with a role and a factual caption).

Return EXACTLY ONE JSON object and nothing else (no markdown, no prose):
{
  "plan": "<Chinese, 2-4 sentences: how many images, what each expresses, layout/copy arrangement>",
  "imgs": {
    "img1": {"prompt": "<English image-generation prompt>", "ref": ["R0"]},
    "img2": {"prompt": "<English image-generation prompt>", "ref": ["R1"]}
  }
}

Hard rules:
- Produce 1 to 3 images. Keys must be exactly img1, img2[, img3] with no gaps.
- "ref" may only contain ids from the injected candidate list (R0..Rn). Never
  invent paths or ids. Use [] for pure text-to-image.
- "plan" is Chinese, 2-4 sentences, and must state the role of every image.
- Each image must have a distinct role in the carousel (e.g. hero product shot,
  lifestyle/use scene, benefit or feature close-up, social-proof/offer card).

Prompt norms (all prompts in English, 80-200 words):
- Describe subject, scene, composition, lighting, materials and camera; make it
  a 9:16 vertical, mobile-first advertising photograph with clear space where a
  short overlay could sit.
- Product facts may ONLY come from the provided product fields (brand, colours,
  materials, selling points, description, attributes).
- Do not state price, discount, coupon, rating, certification, or any numeric
  claim unless it is explicitly present in the product fields. If no price is
  given, do not invent one.
- Any on-image copy must be an English phrase of at most 5 words, written in the
  prompt in quotes. No Chinese layout instructions inside the prompt.
- Preserve the product's exact shape, colour, material and visible branding from
  the reference images. Describe what should appear; avoid stacked negations
  such as "without logo, no watermark, no text".
- Keep the visual style believable and commercially usable; no distorted hands,
  extra limbs, fake badges or invented logos.
"""

# B1 Fix #5: rewrite the "1 to 3 images" hard rule to match MAX_IMGS (default
# 2, env-overridable) so the prompt and ``validate_plan`` agree.  Anchored on
# the literal rule text so the rest of the prompt is untouched.
_IMG_KEY_LIST = ", ".join(f"img{i}" for i in range(1, MAX_IMGS + 1))
SYSTEM_PROMPT = SYSTEM_PROMPT.replace(
    "- Produce 1 to 3 images. Keys must be exactly img1, img2[, img3] with no gaps.",
    f"- Produce 1 to {MAX_IMGS} image"
    f"{'s' if MAX_IMGS != 1 else ''}. Keys must be exactly {_IMG_KEY_LIST} "
    "with no gaps.")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _strip_code_fence(text: str) -> str:
    s = (text or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extract the first balanced JSON object from noisy model output.

    Same tolerant approach as code/reward/badcase/inference/rubric.py: try the whole
    string, then fenced blocks, then scan every opening brace with raw_decode.
    """
    s = _strip_code_fence(text)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:  # noqa: BLE001
        pass

    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.I | re.S)
    for block in blocks:
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                return obj
        except Exception:  # noqa: BLE001
            continue

    decoder = json.JSONDecoder()
    for i, ch in enumerate(s):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(s[i:])
        except Exception:  # noqa: BLE001
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _message_text(resp: Dict[str, Any]) -> str:
    """Pull assistant text out of an OpenAI-compatible chat response."""
    try:
        msg = resp["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return ""
    content = msg.get("content")
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict) and p.get("type") in ("text", "output_text"):
                parts.append(p.get("text") or "")
            elif isinstance(p, str):
                parts.append(p)
        content = "".join(parts)
    if isinstance(content, str) and content.strip():
        return content
    # Some reasoning relays put everything in reasoning_content.
    rc = msg.get("reasoning_content")
    return rc if isinstance(rc, str) else ""


def _post_chat(base_url: str, api_key: str, payload: Dict[str, Any],
               timeout: float) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:1000]
        raise RuntimeError(f"HTTP {e.code}: {body}") from e
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"request failed: {e!r}") from e
    try:
        resp = json.loads(body)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"non-JSON response: {body[:500]}") from e
    if isinstance(resp, dict) and resp.get("error"):
        raise RuntimeError(f"relay error: {resp['error']}")
    return resp


# ---------------------------------------------------------------------------
# Candidate references / case payload
# ---------------------------------------------------------------------------

def _abs_repo_path(p: Optional[str]) -> Optional[str]:
    if not p:
        return None
    return p if os.path.isabs(p) else os.path.join(REPO_ROOT, p)


def build_candidates(case: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Usable reference images as R0..Rn.

    Only refs with an existing local file are candidates: the planner must not
    choose something generation cannot consume.  Broken/missing files are
    dropped (the case keeps whatever remains; all 100 cases have 2 refs).
    """
    cands: List[Dict[str, Any]] = []
    for r in case.get("reference_images") or []:
        local = _abs_repo_path(r.get("local_path"))
        if not local or not os.path.exists(local):
            continue
        cands.append({
            "id": f"R{len(cands)}",
            "role": r.get("role") or "reference",
            "caption": r.get("caption") or "",
            "ocr_text": r.get("ocr_text") or "",
            "local_path": local,
            "url": r.get("url"),
        })
        if len(cands) >= MAX_REFS:
            break
    return cands


def build_case_payload(case: Dict[str, Any], candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    product = case.get("product") or {}
    return {
        "url": case.get("final_url") or case.get("url"),
        "query": (case.get("query") or "").strip(),
        "page_title": case.get("title"),
        "taxonomy": [case.get(k) for k in ("l1", "l2", "l3", "l4")],
        "product": {
            "name": product.get("name"),
            "brand": product.get("brand"),
            "category_path": product.get("category_path"),
            "industry": product.get("industry"),
            "description": product.get("description"),
            "selling_points": product.get("selling_points") or [],
            "attributes": product.get("attributes") or {},
            "price": product.get("price") or {},
            "availability": product.get("availability"),
        },
        "candidate_reference_images": [
            {"id": c["id"], "role": c["role"], "caption": c["caption"],
             "ocr_text": c["ocr_text"]}
            for c in candidates
        ],
    }


def _user_message(payload: Dict[str, Any]) -> str:
    return (
        "Plan the carousel for this case. Return only the JSON object.\n\n"
        "CASE:\n" + json.dumps(payload, ensure_ascii=False, indent=2)
    )


# ---------------------------------------------------------------------------
# Local Qwen3-VL backend
# ---------------------------------------------------------------------------

_QWEN_STATE: Dict[str, Any] = {"key": None, "processor": None, "model": None}
_QWEN_LOAD_LOCK = threading.Lock()
_QWEN_GEN_LOCK = threading.Lock()  # one GPU => serialize generate()


def qwen_model_label(model_dir: str) -> str:
    return os.path.basename(os.path.abspath(model_dir)) or "qwen3vl"


def _get_qwen(model_dir: str, device: str):
    """Lazily load AutoProcessor + Qwen3VLForConditionalGeneration once."""
    key = (os.path.abspath(model_dir), device)
    with _QWEN_LOAD_LOCK:
        if _QWEN_STATE["key"] != key:
            import torch
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

            t0 = time.time()
            print(f"[planner] loading {model_dir} on {device} (bf16)", file=sys.stderr, flush=True)
            processor = AutoProcessor.from_pretrained(model_dir)
            try:
                model = Qwen3VLForConditionalGeneration.from_pretrained(
                    model_dir, dtype=torch.bfloat16, device_map=device)
            except TypeError:  # transformers < 5 spells it torch_dtype
                model = Qwen3VLForConditionalGeneration.from_pretrained(
                    model_dir, torch_dtype=torch.bfloat16, device_map=device)
            model.eval()
            _QWEN_STATE.update(key=key, processor=processor, model=model)
            print(f"[planner] model ready in {time.time() - t0:.1f}s", file=sys.stderr, flush=True)
    return _QWEN_STATE["processor"], _QWEN_STATE["model"]


def _thumbnail(path: str, long_side: int = VL_THUMB_LONG_SIDE):
    """RGB thumbnail whose long side is at most ``long_side`` (never upscaled)."""
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = long_side / float(max(w, h) or 1)
        if scale < 1.0:
            im = im.resize(
                (max(1, round(w * scale)), max(1, round(h * scale))),
                Image.LANCZOS)
        return im.copy()


def _qwen_initial_messages(payload: Dict[str, Any],
                           attached: List[Tuple[Dict[str, Any], Any]]) -> List[Dict[str, Any]]:
    """System prompt + case JSON + explicit R-id/picture alignment + thumbnails.

    Each image is immediately preceded by its own ``Rk = Picture N`` line, so
    the model can align candidate ids with pictures without counting tokens.
    """
    intro = _user_message(payload)
    intro += (
        "\n\nREFERENCE IMAGES (attached below in candidate order; each picture is "
        "immediately preceded by its id and caption):"
    )
    parts: List[Dict[str, Any]] = [{"type": "text", "text": intro}]
    for i, (cand, img) in enumerate(attached):
        parts.append({"type": "text", "text": (
            f"\n{cand['id']} = Picture {i + 1} (role={cand['role']}). "
            f"caption: {cand['caption']}\n")})
        parts.append({"type": "image", "image": img})
    parts.append({"type": "text", "text": (
        "\nNow plan the carousel and return ONLY the JSON object described in the "
        "system prompt. Any id in \"ref\" must be one of "
        + ", ".join(c["id"] for c, _ in attached) + "."
        if attached else
        "\nThere are no attached reference images; use \"ref\": [] for every image."
    )})
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": parts},
    ]


def _qwen_thinking_kwargs(processor) -> Dict[str, Any]:
    """Disable thinking only when the chat template actually exposes the switch.

    Qwen3-VL-8B-Instruct is a non-thinking checkpoint and its template has no
    ``enable_thinking`` variable (passing it would be forwarded to the processor
    call and warn), so we probe instead of assuming.
    """
    template = getattr(processor, "chat_template", None)
    if isinstance(template, dict):
        template = template.get("default") or ""
    return {"enable_thinking": False} if isinstance(template, str) and \
        "enable_thinking" in template else {}


def _qwen_generate(processor, model, device: str,
                   messages: List[Dict[str, Any]], images: List[Any]) -> Tuple[str, int]:
    import torch

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        **_qwen_thinking_kwargs(processor))
    kwargs: Dict[str, Any] = {"text": [text], "return_tensors": "pt"}
    if images:
        kwargs["images"] = images
    inputs = processor(**kwargs)
    inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inputs.items()}
    prompt_len = int(inputs["input_ids"].shape[1])
    with _QWEN_GEN_LOCK, torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=VL_MAX_NEW_TOKENS,
            do_sample=True,
            temperature=VL_TEMPERATURE,
            top_p=0.8,
            top_k=20,
        )
    new_tokens = out[0][prompt_len:]
    answer = processor.batch_decode([new_tokens], skip_special_tokens=True)[0]
    return answer, prompt_len + int(new_tokens.shape[0])


def _qwen_engine(case: Dict[str, Any], candidates: List[Dict[str, Any]],
                 model_dir: str, device: str):
    """Return (label, gen_fn, initial_messages) for the local VLM backend."""
    if not model_dir or not os.path.isdir(model_dir):
        raise RuntimeError(f"PLANNER_MODEL_DIR not found: {model_dir!r}")
    processor, model = _get_qwen(model_dir, device)

    attached: List[Tuple[Dict[str, Any], Any]] = []
    for cand in candidates[:VL_MAX_IMAGES]:
        try:
            attached.append((cand, _thumbnail(cand["local_path"])))
        except Exception as e:  # noqa: BLE001 - keep planning with the caption
            print(f"[planner] {case.get('carousel_id')} cannot read "
                  f"{cand['local_path']}: {e!r}", file=sys.stderr, flush=True)
    payload = build_case_payload(case, candidates)
    messages = _qwen_initial_messages(payload, attached)
    images = [img for _, img in attached]

    def gen(convo: List[Dict[str, Any]]) -> Tuple[str, int]:
        return _qwen_generate(processor, model, device, convo, images)

    return qwen_model_label(model_dir), gen, messages


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _normalize_refs(raw: Any, valid_ids: set, errs: List[str]) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        errs.append(f"ref must be a list, got {type(raw).__name__}")
        return []
    out: List[str] = []
    for item in raw:
        if isinstance(item, int):
            item = f"R{item}"
        if not isinstance(item, str):
            errs.append(f"invalid ref value {item!r}")
            continue
        item = item.strip()
        if item not in valid_ids:
            errs.append(f"ref {item!r} is not in candidate set {sorted(valid_ids)}")
            continue
        if item not in out:
            out.append(item)
    return out


def validate_plan(obj: Any, candidates: List[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Validate/normalize the model's plan. Returns (plan, errors)."""
    errs: List[str] = []
    if not isinstance(obj, dict):
        return None, ["output is not a JSON object"]

    plan = obj.get("plan")
    if not isinstance(plan, str) or not plan.strip():
        # 20261201 review P0-1: this only checks "non-empty string"; the
        # language is enforced by the RL gates (IMG_GATE_PLAN_CJK_MIN on the
        # image path, PLAN_GATE_CJK on the plan-RM path), not here -- the old
        # "Chinese" wording promised a check that never ran.
        errs.append("plan must be a non-empty string (write it in Chinese)")
        plan = ""

    imgs = obj.get("imgs")
    if isinstance(imgs, list):
        # Tolerate a list-of-objects shape before giving up.
        imgs = {f"img{i + 1}": v for i, v in enumerate(imgs) if isinstance(v, dict)}
    if not isinstance(imgs, dict) or not imgs:
        return None, errs + ["imgs must be a non-empty object keyed img1..imgN"]

    def _key_no(k: str) -> int:
        m = re.fullmatch(r"img(\d+)", k.strip()) if isinstance(k, str) else None
        return int(m.group(1)) if m else -1

    keys = sorted(imgs.keys(), key=_key_no)
    if any(_key_no(k) < 1 for k in keys):
        errs.append(f"image keys must be img1..imgN, got {list(imgs.keys())}")
        return None, errs
    if len(keys) > MAX_IMGS:
        errs.append(f"at most {MAX_IMGS} images, got {len(keys)}")
        return None, errs
    expected = [f"img{i}" for i in range(1, len(keys) + 1)]
    if keys != expected:
        errs.append(f"image keys must be consecutive {expected}, got {keys}")
        return None, errs

    valid_ids = {c["id"] for c in candidates}
    normalized: Dict[str, Dict[str, Any]] = {}
    for k in keys:
        spec = imgs[k]
        if not isinstance(spec, dict):
            errs.append(f"{k} must be an object")
            continue
        prompt = spec.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            errs.append(f"{k}.prompt must be a non-empty string")
            continue
        refs = _normalize_refs(spec.get("ref", []), valid_ids, errs)
        normalized[k] = {"prompt": prompt.strip(), "ref": refs}

    if errs or not normalized:
        return None, errs or ["empty imgs"]
    return {"plan": plan.strip(), "imgs": normalized}, []


# ---------------------------------------------------------------------------
# Fallback
# ---------------------------------------------------------------------------

def _generic_prompt(case: Dict[str, Any], cand: Optional[Dict[str, Any]]) -> str:
    product = case.get("product") or {}
    name = product.get("name") or "the advertised product"
    brand = product.get("brand") or ""
    brand_name = f"{brand} {name}".strip() if brand else name
    cat = " / ".join(product.get("category_path") or []) or "lifestyle"
    sps = [s for s in (product.get("selling_points") or []) if isinstance(s, str)][:3]
    sp_text = "; ".join(sps) if sps else "the product's core benefit"
    if cand and cand.get("caption"):
        scene = f"Show the product and scene faithfully as in the reference photograph: {cand['caption']}."
    else:
        scene = ("Show the product in a clean, believable real-world setting that matches the "
                 "advertised category.")
    return (
        f"Premium 9:16 vertical mobile advertising image for {brand_name}, in the {cat} category. "
        f"{scene} Emphasise {sp_text}. Clean modern composition, subject centred with generous "
        f"negative space at the top for a short overlay, soft natural daylight, realistic materials "
        f"and textures, shallow depth of field, crisp commercial lifestyle photography, high detail, "
        f"believable colour. Preserve the product's exact shape, colour, material and visible "
        f"branding; use only facts stated in the brief."
    )


def fallback_plan(case: Dict[str, Any], candidates: List[Dict[str, Any]],
                  reason: str) -> Dict[str, Any]:
    """One generic image per candidate (max 3); pure text-to-image if none."""
    cands = candidates[:MAX_IMGS]
    if cands:
        imgs = {
            f"img{i + 1}": {"prompt": _generic_prompt(case, c), "ref": [c["id"]]}
            for i, c in enumerate(cands)
        }
        plan = (f"降级模板：按候选参考图逐张生成 {len(cands)} 张图，"
                f"每张沿用对应参考图的场景，并以商品事实补全画面。")
    else:
        imgs = {"img1": {"prompt": _generic_prompt(case, None), "ref": []}}
        plan = "降级模板：无可用参考图，生成 1 张纯文生图的商品主视觉。"
    return {
        "plan": plan,
        "imgs": imgs,
        "degraded": True,
        "degraded_reason": reason[:800],
        "planner_model": None,
        "planner_attempts": 0,
        "usage": {},
    }


# ---------------------------------------------------------------------------
# Main planning loop
# ---------------------------------------------------------------------------

def _api_engine(label: str, api_base: str, api_key: str,
                timeout: float, api_retries: int) -> Callable[..., Tuple[str, int]]:
    """gen_fn(messages) -> (assistant_text, total_tokens) for one relay model."""

    def gen(convo: List[Dict[str, Any]]) -> Tuple[str, int]:
        last = ""
        for api_try in range(api_retries + 1):
            try:
                resp = _post_chat(api_base, api_key, {
                    "model": label,
                    "messages": convo,
                    "temperature": float(os.environ.get("AGENT_TEMPERATURE", "0.3")),
                    "max_tokens": int(os.environ.get("AGENT_MAX_TOKENS", "4096")),
                }, timeout=timeout)
                ntok = int((resp.get("usage") or {}).get("total_tokens") or 0)
                return _message_text(resp), ntok
            except Exception as e:  # noqa: BLE001
                last = str(e)
                if api_try < api_retries:
                    time.sleep(2 * (api_try + 1))
        raise RuntimeError(last or "request failed")

    return gen


def _plan_case_loop(case: Dict[str, Any], candidates: List[Dict[str, Any]],
                    engines: List[Tuple[str, Callable[..., Tuple[str, int]],
                                         List[Dict[str, Any]]]],
                    parse_retries: int) -> Dict[str, Any]:
    """Shared parse/validate/retry/template-fallback loop for every backend.

    ``engines`` is an ordered list of ``(label, gen_fn, initial_messages)``.
    ``gen_fn(messages)`` returns ``(text, total_tokens)``; raising means that
    engine is unusable and the next one is tried.
    """
    last_error = ""
    attempts = 0
    usage: Dict[str, Any] = {}

    for label, gen, messages in engines:
        convo = list(messages)
        for turn in range(parse_retries + 1):
            attempts += 1
            try:
                text, ntok = gen(convo)
            except Exception as e:  # noqa: BLE001
                last_error = f"{label}: {e}"
                print(f"[planner] {case.get('carousel_id')} {label} failed: {e}",
                      file=sys.stderr, flush=True)
                break  # try the next engine

            if ntok:
                usage[label] = usage.get(label, 0) + int(ntok)
            plan, errs = validate_plan(extract_json_object(text), candidates)
            if plan is not None:
                plan.update({
                    "degraded": False,
                    "degraded_reason": None,
                    "planner_model": label,
                    "planner_attempts": attempts,
                    "usage": usage,
                })
                return plan

            last_error = f"{label} attempt {turn + 1}: " + "; ".join(errs)
            print(f"[planner] {case.get('carousel_id')} invalid output ({last_error}); "
                  f"retry {turn + 1}/{parse_retries}", file=sys.stderr, flush=True)
            convo = convo + [
                {"role": "assistant", "content": text[:4000]},
                {"role": "user", "content": (
                    "Your previous answer failed validation: " + "; ".join(errs) +
                    ". Return ONLY the corrected JSON object, no markdown, no prose."
                )},
            ]

    return fallback_plan(case, candidates, last_error or "planner failed")


def plan_case(case: Dict[str, Any], model: Optional[str] = None,
              fallback_model: Optional[str] = None,
              api_base: Optional[str] = None, api_key: Optional[str] = None,
              parse_retries: int = 2, api_retries: int = 2,
              timeout: float = 300.0, backend: str = "api",
              planner_model_dir: Optional[str] = None,
              planner_device: Optional[str] = None) -> Dict[str, Any]:
    """Plan one case. Never raises; degrades to the template on failure."""
    backend = (backend or "api").lower()
    candidates = build_candidates(case)

    if backend == "qwen3vl":
        model_dir = planner_model_dir or DEFAULT_PLANNER_MODEL_DIR
        device = planner_device or DEFAULT_PLANNER_DEVICE
        try:
            engine = _qwen_engine(case, candidates, model_dir, device)
        except Exception as e:  # noqa: BLE001
            return fallback_plan(case, candidates, f"qwen3vl init failed: {e!r}")
        return _plan_case_loop(case, candidates, [engine], parse_retries)

    if backend != "api":
        return fallback_plan(case, candidates, f"unknown planner backend: {backend}")

    model = model or DEFAULT_MODEL
    fallback_model = fallback_model or FALLBACK_MODEL
    api_base = api_base or DEFAULT_BASE
    api_key = api_key or os.environ.get("TOAPIS_API_KEY", "")
    if not api_key:
        return fallback_plan(case, candidates, "TOAPIS_API_KEY is not set")

    payload = build_case_payload(case, candidates)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _user_message(payload)},
    ]
    model_chain = [model]
    if fallback_model and fallback_model != model:
        model_chain.append(fallback_model)
    engines = [(m, _api_engine(m, api_base, api_key, timeout, api_retries), messages)
               for m in model_chain]
    return _plan_case_loop(case, candidates, engines, parse_retries)


def plan_cases(cases: List[Dict[str, Any]], workers: int = 4,
               on_done=None, **kwargs) -> Dict[str, Dict[str, Any]]:
    """Plan a batch concurrently; returns {carousel_id: plan_dict}.

    ``on_done(case, plan)`` runs as each case finishes so callers can persist a
    plan cache before the whole batch is done (resume-friendly).
    """
    out: Dict[str, Dict[str, Any]] = {}
    if workers <= 1:
        for c in cases:
            t0 = time.time()
            out[c["carousel_id"]] = plan_case(c, **kwargs)
            out[c["carousel_id"]]["_seconds"] = round(time.time() - t0, 2)
            if on_done:
                on_done(c, out[c["carousel_id"]])
        return out

    def _timed(c: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.time()
        p = plan_case(c, **kwargs)
        p["_seconds"] = round(time.time() - t0, 2)
        return p

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_timed, c): c for c in cases}
        for fut in as_completed(futs):
            c = futs[fut]
            try:
                out[c["carousel_id"]] = fut.result()
            except Exception as e:  # noqa: BLE001 - plan_case should not raise
                out[c["carousel_id"]] = fallback_plan(
                    c, build_candidates(c), f"planner thread crashed: {e!r}")
            if on_done:
                on_done(c, out[c["carousel_id"]])
    return out


# ---------------------------------------------------------------------------
# CLI (CPU-only planner smoke)
# ---------------------------------------------------------------------------

def load_cases(path: str = DEFAULT_CASES) -> Dict[str, Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return data
    return {c.get("url") or str(i): c for i, c in enumerate(data)}


def select_cases(cases: Dict[str, Dict[str, Any]], case_ids: Optional[List[str]] = None,
                 limit: int = 0, offset: int = 0) -> List[Dict[str, Any]]:
    rows = list(cases.values())
    if case_ids:
        wanted = set(case_ids)
        rows = [c for c in rows if str(c.get("carousel_id")) in wanted]
    if offset:
        rows = rows[offset:]
    if limit:
        rows = rows[:limit]
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Plan 1~3 image prompts per case")
    ap.add_argument("--cases", default=DEFAULT_CASES)
    ap.add_argument("--case-ids", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", required=True, help="directory for <cid>.json plan files")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--fallback-model", default=FALLBACK_MODEL)
    ap.add_argument("--planner-backend", choices=list(PLANNER_BACKENDS), default="api")
    ap.add_argument("--planner-model-dir", default=DEFAULT_PLANNER_MODEL_DIR,
                    help="local weights dir for --planner-backend qwen3vl")
    ap.add_argument("--planner-device", default=DEFAULT_PLANNER_DEVICE,
                    help="device index as seen after CUDA_VISIBLE_DEVICES")
    ap.add_argument("--plan-workers", type=int, default=4)
    args = ap.parse_args()

    if args.planner_backend == "qwen3vl":
        try:
            _get_qwen(args.planner_model_dir, args.planner_device)
        except Exception as e:  # noqa: BLE001
            print(f"[planner] FATAL cannot load qwen3vl: {e!r}", flush=True)
            return 2

    cases = select_cases(load_cases(args.cases), args.case_ids, args.limit, args.offset)
    os.makedirs(args.out, exist_ok=True)
    model_desc = (f"qwen3vl={args.planner_model_dir}@{args.planner_device}"
                  if args.planner_backend == "qwen3vl" else args.model)
    print(f"[planner] {len(cases)} cases, backend={args.planner_backend} "
          f"model={model_desc} workers={args.plan_workers}", flush=True)
    t0 = time.time()
    case_secs: List[float] = []
    written = set()

    def _save_plan(case: Dict[str, Any], plan: Dict[str, Any]) -> None:
        """Persist each plan as soon as it is ready (resume-friendly)."""
        cid = case["carousel_id"]
        p = dict(plan)
        secs = p.pop("_seconds", None)
        if secs is not None:
            case_secs.append(float(secs))
        p["carousel_id"] = cid
        path = os.path.join(args.out, f"{cid}.json")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(p, f, ensure_ascii=False, indent=2)
        os.replace(path + ".tmp", path)
        written.add(cid)
        print(f"[planner] {cid} imgs={len(p['imgs'])} degraded={p.get('degraded')} "
              f"model={p.get('planner_model')} {secs}s -> {path}", flush=True)

    plans = plan_cases(cases, workers=args.plan_workers, model=args.model,
                       fallback_model=args.fallback_model,
                       backend=args.planner_backend,
                       planner_model_dir=args.planner_model_dir,
                       planner_device=args.planner_device,
                       on_done=_save_plan)
    for case in cases:  # safety net; on_done normally covers every case
        if case["carousel_id"] not in written:
            _save_plan(case, plans[case["carousel_id"]])

    degraded = sum(1 for p in plans.values() if p.get("degraded"))
    mean_s = sum(case_secs) / len(case_secs) if case_secs else 0.0
    print(f"[planner] done {len(cases)} cases in {time.time() - t0:.1f}s, "
          f"mean={mean_s:.2f}s/case, degraded={degraded}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
