#!/usr/bin/env python3
"""Photo restoration with local open-source models (Qwen-Image-Edit-2511 / FLUX.3 klein).

Goal: denoise + natural color + sharper detail, identity/structure untouched, 2K output.

    python3 code/agent/restore_photo.py --in photo.jpg --out /tmp/restored.png \
        --model qwen-image-edit --size 1536x2048 --steps 40

Notes
- Qwen-Image-Edit-2511 is a 20B DiT: at 2K the latents + text encoder do not fit one
  80G card, so use --device-map balanced to shard across both cards.
- Keep the edit conservative: one restoration instruction, no aesthetic rewriting,
  otherwise the model "improves" faces (identity drift) — the exact failure the user
  forbids.
"""

from __future__ import annotations

import argparse
import os
import time

import torch
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DIRS = {
    "qwen-image-edit": os.environ.get("QWEN_EDIT_DIR", "/mnt/local/localcache00/qwen_edit"),
    "flux-3-klein": os.environ.get("KLEIN_DIR", "/mnt/local/localcache00/klein"),
}

RESTORE_PROMPT = (
    "Restore this old photograph to look like it was just taken today. "
    "Remove noise, grain and compression artifacts; make colors natural and vivid; "
    "sharpen fine details, the child's face, skin, eyes, hair and clothing texture. "
    "Keep everything structurally identical: the same child, same face and expression, "
    "same pose, same hat and clothes and their colors, same walker, same background "
    "buildings and truck, same framing. Do not add, remove or move anything."
)
NEGATIVE = (
    "changed identity, different face, altered pose, extra limbs, distorted structure, "
    "color shift, oversaturated, plastic skin, blurry, artifacts, text, watermark, crop"
)


def parse_size(s: str) -> tuple[int, int]:
    w, h = s.lower().split("x")
    return int(w), int(h)


def load_image(path: str, size: tuple[int, int]) -> Image.Image:
    im = Image.open(path).convert("RGB")
    if size and im.size != size:
        # keep aspect: fit inside target box, then caller pads only if needed
        im = im.resize(size, Image.Resampling.LANCZOS)
    return im


def run_qwen_edit(args, image: Image.Image) -> Image.Image:
    from diffusers import QwenImageEditPlusPipeline

    kw = {"torch_dtype": torch.bfloat16}
    if args.device_map:
        kw["device_map"] = args.device_map
        kw["max_memory"] = {0: "70GiB", 1: "70GiB", "cpu": "200GiB"}
    print(f"[restore] loading qwen-image-edit from {args.model_dir} ({args.device_map or 'single-gpu'})", flush=True)
    pipe = QwenImageEditPlusPipeline.from_pretrained(args.model_dir, **kw)
    if not args.device_map:
        pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    print("[restore] pipeline ready", flush=True)
    t0 = time.time()
    out = pipe(
        image=[image],
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        height=image.height,
        width=image.width,
        num_inference_steps=args.steps,
        true_cfg_scale=args.cfg,
        generator=torch.Generator(device="cuda").manual_seed(args.seed),
    ).images[0]
    print(f"[restore] qwen-edit done in {time.time() - t0:.1f}s", flush=True)
    return out


def run_klein(args, image: Image.Image) -> Image.Image:
    """FLUX 3 klein image conditioning (same path as the carousel generator)."""
    import sys as _sys

    _sys.path.insert(0, os.path.join(REPO_ROOT, "code", "image_gen"))
    from diffusers import ModularPipeline

    blocks = ModularPipeline.from_pretrained(args.model_dir).blocks
    blocks.sub_blocks.pop("prompt_upsampler", None)
    blocks.sub_blocks.pop("prompt_upsampler_processor", None)
    pipe = blocks.init_pipeline(args.model_dir)
    pipe.load_components(names=["text_encoder", "tokenizer", "transformer", "vae"],
                         dtype={"vae": torch.float32, "default": torch.bfloat16})
    for name in ("text_encoder", "transformer", "vae"):
        comp = getattr(pipe, name, None)
        if comp is not None:
            comp.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    print("[restore] klein pipeline ready", flush=True)
    t0 = time.time()
    out = pipe(
        prompt=args.prompt,
        image=[image],
        height=image.height,
        width=image.width,
        num_inference_steps=args.steps,
        generator=torch.Generator(device="cuda").manual_seed(args.seed),
        output="images",
    )[0]
    print(f"[restore] klein done in {time.time() - t0:.1f}s", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="qwen-image-edit",
                    choices=["qwen-image-edit", "flux-3-klein"])
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--size", default="", help="WxH; empty = native size of the input")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--cfg", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=20261116)
    ap.add_argument("--device-map", default="balanced")
    ap.add_argument("--prompt", default=RESTORE_PROMPT)
    ap.add_argument("--negative-prompt", default=NEGATIVE)
    args = ap.parse_args()
    args.model_dir = args.model_dir or DEFAULT_DIRS[args.model]

    size = parse_size(args.size) if args.size else None
    image = load_image(args.inp, size)
    print(f"[restore] input {args.inp} -> working size {image.size}", flush=True)

    out = run_qwen_edit(args, image) if args.model == "qwen-image-edit" else run_klein(args, image)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.save(args.out)
    print(f"[restore] saved {args.out} size={out.size}", flush=True)


if __name__ == "__main__":
    main()
