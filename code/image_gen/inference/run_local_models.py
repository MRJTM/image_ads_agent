#!/usr/bin/env python3
"""Run open-weight image models on the 100-case comparison set (GPU required).

Models:
  qwen-image-2.1      Qwen/Qwen-Image-2.1          (7B DiT + 8B encoder)
  qwen-image-edit     Qwen/Qwen-Image-Edit-2511    (20B editing model)
  flux-2-dev          black-forest-labs/FLUX.2-dev (32B + 24B encoder)
  flux-3-klein        black-forest-labs/flux-3-image-klein (5.55B)

The script loads one pipeline at a time, generates 9:16 images from the 2
reference images + prompt in cases.json, and writes PNGs to
image_gen_baseline/outputs/<carousel_id>/<model>.png.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback

import torch
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
BASE = os.path.join(REPO_ROOT, "tmp/output/20261111_045200_image_gen_baseline_flux-gemini")
CASES = os.path.join(BASE, "cases.json")
OUT = os.path.join(BASE, "outputs")
RESULTS = os.path.join(BASE, "local_results.json")
MODEL_DIRS = {
    "qwen-image-2.1": os.path.join(REPO_ROOT, "tmp/models/Qwen/Qwen-Image-2.1"),
    "qwen-image-edit": os.path.join(REPO_ROOT, "tmp/models/Qwen/Qwen-Image-Edit-2511"),
    "flux-2-dev": os.environ.get("FLUX2_DEV_DIR")
    or os.path.join(REPO_ROOT, "tmp/models/black-forest-labs/FLUX.2-dev"),
    "flux-3-klein": os.path.join(REPO_ROOT, "tmp/models/black-forest-labs/flux-3-image-klein"),
}
WIDTH, HEIGHT = 768, 1344  # 9:16, divisible by 32


def load_refs(case):
    """Load readable reference images; skip corrupt files and fall back to the
    original carousel first image. Never raises (a bad ref must not kill the run)."""
    def _read(path):
        with Image.open(path) as im:
            img = im.convert("RGB")
            if min(img.size) < 64:
                # FLUX.2's image processor rejects refs below 64px on either
                # side (case 7698820151835102495 has a 50x58 ref).
                s = 64.0 / min(img.size)
                img = img.resize(
                    (max(64, int(round(img.width * s))),
                     max(64, int(round(img.height * s)))),
                    getattr(Image, "Resampling", Image).BICUBIC,
                )
            return img.copy()

    refs = []
    for r in case.get("reference_images") or []:
        p = r.get("local_path")
        if not p:
            continue
        p = os.path.join(REPO_ROOT, p)
        if not os.path.exists(p):
            continue
        try:
            refs.append(_read(p))
        except Exception:
            continue
    if not refs:
        p = case.get("carousel_first_local_path")
        if p:
            p = os.path.join(REPO_ROOT, p)
            try:
                refs.append(_read(p))
            except Exception:
                pass
    return refs


def save_image(img, cid, slug):
    out = os.path.join(OUT, cid, f"{slug}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    img.save(out)
    return out


def run_qwen_21(cases, args):
    from diffusers import QwenImage21Pipeline
    path = MODEL_DIRS["qwen-image-2.1"]
    pipe = QwenImage21Pipeline.from_pretrained(path, torch_dtype=torch.bfloat16)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=False)
    results = []
    for i, case in enumerate(cases, 1):
        cid = case["carousel_id"]
        out = os.path.join(OUT, cid, "qwen_image_2_1.png")
        if os.path.exists(out) and os.path.getsize(out) > 5000:
            results.append({"carousel_id": cid, "model": "qwen-image-2.1", "ok": True, "skipped": True})
            continue
        refs = load_refs(case)
        t0 = time.time()
        try:
            print(f"[qwen21] {cid} refs={len(refs)} generating...", flush=True)
            gen = torch.Generator(device="cuda").manual_seed(20261111 + i)
            img = pipe(
                image=refs,
                prompt=case["prompt"],
                negative_prompt=case.get("negative_prompt"),
                height=HEIGHT,
                width=WIDTH,
                num_inference_steps=args.steps,
                true_cfg_scale=args.cfg,
                output_resolution=1024,
                generator=gen,
            ).images[0]
            save_image(img, cid, "qwen_image_2_1")
            results.append({"carousel_id": cid, "model": "qwen-image-2.1", "ok": True,
                            "seconds": round(time.time() - t0, 1)})
        except Exception as e:  # noqa: BLE001
            results.append({"carousel_id": cid, "model": "qwen-image-2.1", "ok": False,
                            "error": repr(e)[:500], "seconds": round(time.time() - t0, 1)})
            traceback.print_exc()
        print(f"[qwen21 {i}/{len(cases)}] {cid} {results[-1].get('seconds')}s ok={results[-1]['ok']}")
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    return results


def run_qwen_edit(cases, args):
    from diffusers import QwenImageEditPlusPipeline
    path = MODEL_DIRS["qwen-image-edit"]
    load_kwargs = {"torch_dtype": torch.bfloat16}
    if args.qwen_edit_device_map:
        load_kwargs["device_map"] = args.qwen_edit_device_map
        print(f"[qwen-edit] loading with device_map={args.qwen_edit_device_map}", flush=True)
    pipe = QwenImageEditPlusPipeline.from_pretrained(path, **load_kwargs)
    if not args.qwen_edit_device_map:
        print("[qwen-edit] moving pipeline to cuda...", flush=True)
        pipe.to("cuda")
    print("[qwen-edit] pipeline ready", flush=True)
    pipe.set_progress_bar_config(disable=True)
    results = []
    for i, case in enumerate(cases, 1):
        cid = case["carousel_id"]
        out = os.path.join(OUT, cid, "qwen_image_edit_2511.png")
        if os.path.exists(out) and os.path.getsize(out) > 5000:
            results.append({"carousel_id": cid, "model": "qwen-image-edit", "ok": True, "skipped": True})
            continue
        refs = load_refs(case)
        t0 = time.time()
        print(f"[qwen-edit] {cid} refs={len(refs)} generating...", flush=True)
        try:
            gen = torch.Generator(device="cuda").manual_seed(20261111 + i)
            img = pipe(
                image=refs,
                prompt=case["prompt"],
                negative_prompt=case.get("negative_prompt"),
                height=HEIGHT,
                width=WIDTH,
                num_inference_steps=args.edit_steps,
                true_cfg_scale=args.edit_cfg,
                generator=gen,
            ).images[0]
            save_image(img, cid, "qwen_image_edit_2511")
            results.append({"carousel_id": cid, "model": "qwen-image-edit", "ok": True,
                            "seconds": round(time.time() - t0, 1)})
        except Exception as e:  # noqa: BLE001
            results.append({"carousel_id": cid, "model": "qwen-image-edit", "ok": False,
                            "error": repr(e)[:500], "seconds": round(time.time() - t0, 1)})
            traceback.print_exc()
        print(f"[qwen-edit {i}/{len(cases)}] {cid} {results[-1].get('seconds')}s ok={results[-1]['ok']}")
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    return results


def run_flux2_dev(cases, args):
    from diffusers import Flux2Pipeline
    path = MODEL_DIRS["flux-2-dev"]
    load_kwargs = {"torch_dtype": torch.bfloat16}
    if args.flux2_device_map:
        load_kwargs["device_map"] = args.flux2_device_map
        if args.flux2_max_memory:
            load_kwargs["max_memory"] = {0: args.flux2_max_memory, "cpu": "180GiB"}
        print(f"[flux2dev] loading with device_map={args.flux2_device_map} max_memory={args.flux2_max_memory}", flush=True)
    pipe = Flux2Pipeline.from_pretrained(path, **load_kwargs)
    # 32B transformer + 24B text encoder does not fit one 80GB H100 in bf16.
    # `enable_model_cpu_offload` is not reliable for this pipeline (the 32B
    # transformer can stay on CPU and a single step then takes minutes), so the
    # default path precomputes the text embeds on GPU and keeps the DiT resident.
    if args.flux2_device_map:
        # Components are already placed by accelerate; do not call .to().
        embeds = None
    elif args.flux2_precompute:
        print("[flux2dev] precomputing text embeds on GPU...", flush=True)
        pipe.text_encoder.to("cuda")
        embeds = []
        with torch.no_grad():
            for case in cases:
                emb, _ = pipe.encode_prompt(
                    case["prompt"], device="cuda", num_images_per_prompt=1
                )
                embeds.append(emb.float().cpu())
        pipe.text_encoder.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        pipe.transformer.to("cuda")
        pipe.vae.to("cuda")
        print(f"[flux2dev] precomputed {len(embeds)} embeds; DiT on cuda", flush=True)
    elif args.flux2_embeds:
        print(f"[flux2dev] loading precomputed embeds {args.flux2_embeds}", flush=True)
        embeds = torch.load(args.flux2_embeds, map_location="cpu")
        print("[flux2dev] moving transformer+vae to cuda...", flush=True)
        pipe.transformer.to("cuda")
        pipe.vae.to("cuda")
        print("[flux2dev] transformer ready", flush=True)
    elif args.flux2_sequential:
        pipe.enable_sequential_cpu_offload()
        embeds = None
    elif args.cpu_offload:
        pipe.enable_model_cpu_offload()
        embeds = None
    else:
        pipe.to("cuda")
        embeds = None
    pipe.set_progress_bar_config(disable=False)
    results = []
    for i, case in enumerate(cases, 1):
        cid = case["carousel_id"]
        out = os.path.join(OUT, cid, "flux_2_dev.png")
        if os.path.exists(out) and os.path.getsize(out) > 5000:
            results.append({"carousel_id": cid, "model": "flux-2-dev", "ok": True, "skipped": True})
            continue
        refs = load_refs(case)
        t0 = time.time()
        print(f"[flux2dev] {cid} refs={len(refs)} generating...", flush=True)
        try:
            gen = torch.Generator(device="cuda").manual_seed(20261111 + i)

            def _cb(_pipe, step, _timestep, cbkw):
                print(f"[flux2dev] {cid} step {step + 1}/{args.flux_steps}", flush=True)
                return cbkw

            kwargs = {}
            if embeds is not None:
                emb = embeds[cid] if isinstance(embeds, dict) else embeds[i - 1]
                kwargs["prompt_embeds"] = emb.to("cuda", dtype=torch.bfloat16)
            else:
                kwargs["prompt"] = case["prompt"]
            img = pipe(
                image=refs,
                height=HEIGHT,
                width=WIDTH,
                num_inference_steps=args.flux_steps,
                guidance_scale=args.flux_cfg,
                generator=gen,
                callback_on_step_end=_cb,
                **kwargs,
            ).images[0]
            save_image(img, cid, "flux_2_dev")
            results.append({"carousel_id": cid, "model": "flux-2-dev", "ok": True,
                            "seconds": round(time.time() - t0, 1)})
        except Exception as e:  # noqa: BLE001
            results.append({"carousel_id": cid, "model": "flux-2-dev", "ok": False,
                            "error": repr(e)[:500], "seconds": round(time.time() - t0, 1)})
            traceback.print_exc()
        print(f"[flux2dev {i}/{len(cases)}] {cid} {results[-1].get('seconds')}s ok={results[-1]['ok']}")
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    return results


def run_flux3_klein(cases, args):
    """FLUX 3 Klein: use the modular pipeline with the prompt upsampler removed.

    The model card uses `ModularPipeline.from_pretrained` and runs a 9B prompt
    upsampler by default. Our prompts are already full captions, so pop the
    upsampler sub-block (saves ~28GB and the separate `-pup` download).
    """
    from diffusers import ModularPipeline
    path = MODEL_DIRS["flux-3-klein"]
    print("[flux3klein] loading blocks...", flush=True)
    blocks = ModularPipeline.from_pretrained(path).blocks
    blocks.sub_blocks.pop("prompt_upsampler", None)
    blocks.sub_blocks.pop("prompt_upsampler_processor", None)
    pipe = blocks.init_pipeline(path)
    print("[flux3klein] loading components...", flush=True)
    # Do NOT load prompt_upsampler / prompt_upsampler_processor: they live in a
    # separate 9B repo (flux-3-image-klein-pup) that we intentionally skip.
    pipe.load_components(
        names=["text_encoder", "tokenizer", "transformer", "vae"],
        dtype={"vae": torch.float32, "default": torch.bfloat16},
    )
    print("[flux3klein] moving components to cuda...", flush=True)
    for name in ("text_encoder", "transformer", "vae"):
        comp = getattr(pipe, name, None)
        if comp is None:
            continue
        print(f"[flux3klein] moving {name}...", flush=True)
        comp.to("cuda")
    print("[flux3klein] pipeline ready", flush=True)
    results = []
    for i, case in enumerate(cases, 1):
        cid = case["carousel_id"]
        out = os.path.join(OUT, cid, "flux_3_klein.png")
        if os.path.exists(out) and os.path.getsize(out) > 5000:
            results.append({"carousel_id": cid, "model": "flux-3-klein", "ok": True, "skipped": True})
            continue
        refs = load_refs(case)
        t0 = time.time()
        print(f"[flux3klein] {cid} refs={len(refs)} generating...", flush=True)
        try:
            gen = torch.Generator(device="cuda").manual_seed(20261111 + i)
            img = pipe(
                prompt=case["prompt"],
                image=refs,
                height=HEIGHT,
                width=WIDTH,
                num_inference_steps=args.flux3_steps,
                generator=gen,
                output="images",
            )[0]
            save_image(img, cid, "flux_3_klein")
            results.append({"carousel_id": cid, "model": "flux-3-klein", "ok": True,
                            "seconds": round(time.time() - t0, 1)})
        except Exception as e:  # noqa: BLE001
            results.append({"carousel_id": cid, "model": "flux-3-klein", "ok": False,
                            "error": repr(e)[:800], "seconds": round(time.time() - t0, 1)})
            traceback.print_exc()
        print(f"[flux3klein {i}/{len(cases)}] {cid} {results[-1].get('seconds')}s ok={results[-1]['ok']}")
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    return results


RUNNERS = {
    "qwen-image-2.1": run_qwen_21,
    "qwen-image-edit": run_qwen_edit,
    "flux-2-dev": run_flux2_dev,
    "flux-3-klein": run_flux3_klein,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(RUNNERS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--edit-steps", type=int, default=50)
    ap.add_argument("--edit-cfg", type=float, default=4.0)
    ap.add_argument("--flux-steps", type=int, default=50)
    ap.add_argument("--flux-cfg", type=float, default=4.0)
    ap.add_argument("--flux3-steps", type=int, default=16)
    ap.add_argument("--flux3-cfg", type=float, default=4.0)
    ap.add_argument("--cpu-offload", action="store_true", default=True)
    ap.add_argument("--no-cpu-offload", dest="cpu_offload", action="store_false")
    ap.add_argument("--flux2-sequential", action="store_true",
                    help="use sequential CPU offload for FLUX.2 [dev] (slower, lower VRAM)")
    ap.add_argument("--flux2-precompute", action="store_true",
                    help="precompute FLUX.2 text embeds on GPU, then keep the DiT resident")
    ap.add_argument("--flux2-embeds", default=None,
                    help="precomputed FLUX.2 prompt embeds .pt (skips text encoder on GPU)")
    ap.add_argument("--flux2-device-map", default=None,
                    help="load FLUX.2 with accelerate device_map (e.g. balanced on 2 GPUs)")
    ap.add_argument("--flux2-max-memory", default=None,
                    help="GPU max_memory for device_map=auto, e.g. 70GiB")
    ap.add_argument("--qwen-edit-device-map", default=None,
                    help="load Qwen-Image-Edit with accelerate device_map (e.g. cuda)")
    args = ap.parse_args()

    print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    cases = list(json.load(open(CASES, encoding="utf-8")).values())
    if args.end and args.end > args.start:
        cases = cases[args.start:args.end]
    elif args.start:
        cases = cases[args.start:]
    if args.limit:
        cases = cases[: args.limit]
    os.makedirs(OUT, exist_ok=True)
    all_results = []
    for model in args.models:
        if model not in RUNNERS:
            print("unknown model", model)
            continue
        path = MODEL_DIRS[model]
        if not os.path.isdir(path) or not os.listdir(path):
            print(f"skip {model}: missing weights at {path}")
            continue
        print(f"=== running {model} on {len(cases)} cases ===")
        try:
            all_results.extend(RUNNERS[model](cases, args))
        except Exception as e:  # noqa: BLE001
            print(f"FATAL {model}: {e!r}")
            traceback.print_exc()
            all_results.append({"model": model, "ok": False, "fatal": repr(e)[:800]})
    # Merge with previous chunks/models instead of overwriting the whole file.
    merged = {}
    if os.path.exists(RESULTS):
        try:
            for r in json.load(open(RESULTS, encoding="utf-8")):
                if r.get("carousel_id"):
                    merged[(r.get("model"), r["carousel_id"])] = r
        except Exception:
            pass
    for r in all_results:
        if r.get("carousel_id"):
            merged[(r.get("model"), r["carousel_id"])] = r
    out = list(merged.values())
    # A successful run for a model makes its old fatal record obsolete.
    for m in set(args.models):
        if any(x.get("model") == m and x.get("ok") for x in out):
            out = [x for x in out if not (x.get("model") == m and x.get("fatal"))]
    # Keep fatal-only records for models that never produced a case result.
    for r in all_results:
        if r.get("fatal") and not any(x.get("model") == r.get("model") and x.get("ok") for x in out):
            out.append(r)
    with open(RESULTS + ".tmp", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    os.replace(RESULTS + ".tmp", RESULTS)
    print("wrote", RESULTS)


if __name__ == "__main__":
    main()
