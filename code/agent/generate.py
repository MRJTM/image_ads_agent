#!/usr/bin/env python3
"""Local image generation for the agent baseline.

Wraps the same FLUX pipelines used by code/image_gen/run_local_models.py, but
generates from per-image ``(prompt, ref_paths)`` specs instead of one prompt per
case.

Models:
  flux-3-klein (default)  5.6B modular pipeline, upsampler removed
  flux-2-dev   (control)  32B pipeline; uses both GPUs via device_map or (when
                          no device_map) precomputes text embeds on one GPU

Env overrides:
  KLEIN_DIR          default /mnt/local/localcache00/klein if present,
                     else $M/tmp/models/black-forest-labs/flux-3-image-klein
  FLUX2_DEV_DIR      default $M/tmp/models/black-forest-labs/FLUX.2-dev
  FLUX2_DEVICE_MAP   e.g. "balanced" (2 GPUs) or "cuda" (single GPU)
  FLUX2_MAX_MEMORY   e.g. "70GiB" (only with device_map=auto)
  CUDA_VISIBLE_DEVICES  card selection (single-card default: 0)
"""
from __future__ import annotations

import hashlib
import gc
import os
import sys
import time
from typing import Any, Dict, List, Optional

from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WIDTH, HEIGHT = 768, 1344  # 9:16, divisible by 32 (same as the comparison set)
DEFAULT_STEPS = {"flux-3-klein": 16, "flux-2-dev": 50,
                 "minimax-h3": None, "minimax-h3-image": None}
API_MODELS = ("minimax-h3", "minimax-h3-image")
API_IMAGE_SIZE = "768x1344"


def _first_existing(*paths: Optional[str]) -> Optional[str]:
    for p in paths:
        if p and os.path.isdir(p) and os.listdir(p):
            return p
    return None


def klein_pylibs_dir() -> Optional[str]:
    """The FLUX.3 modular blocks need transformers>=5 (Qwen3.5 for the upsampler
    module import, even though the upsampler itself is popped).  The base
    venv is pinned to transformers 4.57.6 for FLUX.2, so overlay the validated
    py311 tree that carries transformers 5.22.2 + diffusers 0.42.1."""
    return _first_existing(
        os.environ.get("KLEIN_PYLIBS"),
        "/mnt/local/localcache00/pylibs_klein",
        os.path.join(REPO_ROOT, "tmp/pylibs/imagegen_py311"),
    )


def resolve_model_dir(model: str) -> str:
    if model == "flux-3-klein":
        p = _first_existing(
            os.environ.get("KLEIN_DIR"),
            "/mnt/local/localcache00/klein",
            os.path.join(REPO_ROOT, "tmp/models/black-forest-labs/flux-3-image-klein"),
        )
    elif model == "flux-2-dev":
        p = _first_existing(
            os.environ.get("FLUX2_DEV_DIR"),
            "/mnt/local/localcache00/flux2dev",
            os.path.join(REPO_ROOT, "tmp/models/black-forest-labs/FLUX.2-dev"),
        )
    else:
        raise ValueError(f"unknown gen model {model!r} (expected flux-3-klein or flux-2-dev)")
    if not p:
        raise FileNotFoundError(f"no weights found for {model}")
    return p


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def load_ref_image(path: str) -> Optional[Image.Image]:
    """Read a reference image; return None when unreadable. Never raises."""
    try:
        with Image.open(path) as im:
            img = im.convert("RGB")
            if min(img.size) < 64:
                # The image processor rejects refs below 64px on either side.
                s = 64.0 / min(img.size)
                img = img.resize(
                    (max(64, int(round(img.width * s))),
                     max(64, int(round(img.height * s)))),
                    getattr(Image, "Resampling", Image).BICUBIC,
                )
            return img.copy()
    except Exception:  # noqa: BLE001
        return None


def load_refs(paths: List[str]) -> List[Image.Image]:
    refs = []
    for p in paths:
        img = load_ref_image(p)
        if img is not None:
            refs.append(img)
    return refs


def make_seed(cid: str, key: str, base: int = 20261115) -> int:
    h = hashlib.sha1(f"{cid}:{key}".encode("utf-8")).hexdigest()
    return (base + int(h[:8], 16)) % (2**31 - 1)


def verify_image(path: str) -> bool:
    """PIL-openable and non-trivial size."""
    try:
        if not os.path.exists(path) or os.path.getsize(path) < 5000:
            return False
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            return im.width >= 256 and im.height >= 256
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class ImageGenerator:
    """One loaded pipeline, N per-image generation calls."""

    def __init__(self, model: str, steps: Optional[int] = None):
        self.model = model
        self.steps = int(steps or DEFAULT_STEPS.get(model, 20))
        self.pipe = None
        self._flux2_embeds: Optional[List[Any]] = None

    # -- loading ------------------------------------------------------------
    def load(self) -> None:
        model_dir = resolve_model_dir(self.model)
        print(f"[gen] loading {self.model} from {model_dir}", flush=True)
        t0 = time.time()
        if self.model == "flux-3-klein":
            self._load_klein(model_dir)
        else:
            self._load_flux2(model_dir)
        print(f"[gen] {self.model} ready in {time.time() - t0:.1f}s", flush=True)

    def _load_klein(self, model_dir: str) -> None:
        pylibs = klein_pylibs_dir()
        if pylibs:
            sys.path.insert(0, pylibs)
            # The base venv's sitecustomize.py preloads huggingface_hub 0.36.2
            # at interpreter startup; transformers 5.x needs >=1.0.  Drop the
            # preloaded package so the overlay's 2.4.0 wins.
            for name in [m for m in sys.modules
                         if m == "huggingface_hub" or m.startswith("huggingface_hub.")]:
                sys.modules.pop(name, None)
            print(f"[gen] klein pylibs overlay: {pylibs}", flush=True)
        import torch
        import transformers
        from diffusers import ModularPipeline

        if not hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
            raise RuntimeError(
                f"transformers {transformers.__version__} lacks Qwen3_5ForConditionalGeneration; "
                "set KLEIN_PYLIBS to $M/tmp/pylibs/imagegen_py311 (transformers 5.22.2)"
            )
        print(f"[gen] diffusers/transformers for klein: "
              f"{__import__('diffusers').__version__}/{transformers.__version__}", flush=True)

        blocks = ModularPipeline.from_pretrained(model_dir).blocks
        blocks.sub_blocks.pop("prompt_upsampler", None)
        blocks.sub_blocks.pop("prompt_upsampler_processor", None)
        pipe = blocks.init_pipeline(model_dir)
        pipe.load_components(
            names=["text_encoder", "tokenizer", "transformer", "vae"],
            dtype={"vae": torch.float32, "default": torch.bfloat16},
        )
        for name in ("text_encoder", "transformer", "vae"):
            comp = getattr(pipe, name, None)
            if comp is not None:
                comp.to("cuda")
        self.pipe = pipe

    def _load_flux2(self, model_dir: str) -> None:
        import torch
        from diffusers import Flux2Pipeline

        device_map = os.environ.get("FLUX2_DEVICE_MAP")
        load_kwargs: Dict[str, Any] = {"torch_dtype": torch.bfloat16}
        if device_map:
            load_kwargs["device_map"] = device_map
            max_mem = os.environ.get("FLUX2_MAX_MEMORY")
            if max_mem:
                load_kwargs["max_memory"] = {0: max_mem, "cpu": "180GiB"}
            print(f"[gen] flux2 device_map={device_map} max_memory={max_mem}", flush=True)
        self.pipe = Flux2Pipeline.from_pretrained(model_dir, **load_kwargs)
        self._flux2_device_map = device_map
        if not device_map:
            # 32B DiT + 24B encoder does not fit an 80GB card together:
            # encode all prompts first, then keep the DiT resident.
            print("[gen] flux2 single-GPU mode: embeddings precomputed in prepare()",
                  flush=True)

    # -- optional bulk preparation -----------------------------------------
    def prepare(self, prompts: List[str]) -> None:
        """Precompute text embeds for flux-2-dev when running without device_map."""
        if self.model != "flux-2-dev" or getattr(self, "_flux2_device_map", None):
            return
        import torch

        print(f"[gen] flux2 precomputing {len(prompts)} prompt embeds on GPU...", flush=True)
        self.pipe.text_encoder.to("cuda")
        embeds = []
        with torch.no_grad():
            for p in prompts:
                emb, _ = self.pipe.encode_prompt(p, device="cuda", num_images_per_prompt=1)
                embeds.append(emb.float().cpu())
        self.pipe.text_encoder.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        self.pipe.transformer.to("cuda")
        self.pipe.vae.to("cuda")
        self._flux2_embeds = embeds
        print("[gen] flux2 prompt embeds ready; DiT on cuda", flush=True)

    # -- generation ---------------------------------------------------------
    def generate(self, prompt: str, ref_paths: List[str], out_path: str,
                 seed: int, prompt_index: Optional[int] = None) -> Dict[str, Any]:
        """Generate one image. Returns {ok, error, seconds, refs_used, size}."""
        t0 = time.time()
        result: Dict[str, Any] = {"ok": False, "error": None, "seconds": 0.0,
                                  "refs_used": 0, "size": None}
        refs = load_refs(ref_paths)
        result["refs_used"] = len(refs)
        os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
        tmp = out_path + ".tmp.png"
        try:
            import torch

            gen = torch.Generator(device="cuda").manual_seed(int(seed))
            if self.model == "flux-3-klein":
                kwargs: Dict[str, Any] = dict(
                    prompt=prompt,
                    height=HEIGHT,
                    width=WIDTH,
                    num_inference_steps=self.steps,
                    generator=gen,
                    output="images",
                )
                if refs:
                    kwargs["image"] = refs
                img = self.pipe(**kwargs)[0]
            else:
                kwargs = dict(
                    height=HEIGHT,
                    width=WIDTH,
                    num_inference_steps=self.steps,
                    guidance_scale=4.0,
                    generator=gen,
                )
                if refs:
                    kwargs["image"] = refs
                if self._flux2_embeds is not None and prompt_index is not None:
                    kwargs["prompt_embeds"] = self._flux2_embeds[prompt_index].to(
                        "cuda", dtype=torch.bfloat16)
                else:
                    kwargs["prompt"] = prompt
                img = self.pipe(**kwargs).images[0]

            img.save(tmp, format="PNG")
            if not verify_image(tmp):
                raise RuntimeError("generated image failed validation")
            os.replace(tmp, out_path)
            result["ok"] = True
            result["size"] = [img.width, img.height]
        except Exception as e:  # noqa: BLE001
            result["error"] = repr(e)[:1000]
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
        result["seconds"] = round(time.time() - t0, 2)
        return result

    def close(self) -> None:
        try:
            import torch
            del self.pipe
            self.pipe = None
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


class ApiImageGenerator:
    """ToAPIs-hosted generator (minimax-h3), same interface as ImageGenerator.

    v1 is prompt-only: reference images are ignored and no sampler steps apply.
    """

    def __init__(self, model: str, steps: Optional[int] = None):
        self.model = model
        self.steps = None
        self.client_model = "minimax-h3-image"
        self.size = API_IMAGE_SIZE

    def load(self) -> None:
        pass

    def prepare(self, prompts: List[str]) -> None:
        pass

    def generate(self, prompt: str, ref_paths: List[str], out_path: str,
                 seed: int, prompt_index: Optional[int] = None) -> Dict[str, Any]:
        t0 = time.time()
        result: Dict[str, Any] = {"ok": False, "error": None, "seconds": 0.0,
                                  "refs_used": 0, "size": self.size}
        os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
        try:
            image_gen_dir = os.path.join(REPO_ROOT, "code/image_gen")
            if image_gen_dir not in sys.path:
                sys.path.insert(0, image_gen_dir)
            import toapis_image

            ok, info = toapis_image.generate(
                prompt, out_path, self.client_model, size=self.size)
            if ok and (not os.path.exists(out_path) or os.path.getsize(out_path) <= 5000):
                ok, info = False, f"invalid output: {info}"
            result["ok"] = bool(ok)
            if not ok:
                result["error"] = str(info)[:200]
        except Exception as e:  # noqa: BLE001
            result["error"] = repr(e)[:200]
        result["seconds"] = round(time.time() - t0, 1)
        return result

    def close(self) -> None:
        pass


def create_generator(model: str, steps: Optional[int] = None):
    if model in API_MODELS:
        gen = ApiImageGenerator(model, steps=steps)
        gen.load()
        return gen
    gen = ImageGenerator(model, steps=steps)
    gen.load()
    return gen
