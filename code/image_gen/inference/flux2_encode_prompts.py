#!/usr/bin/env python3
"""Precompute FLUX.2 [dev] prompt embeddings on a single H100.

Why: FLUX.2 [dev] is 32B transformer + 24B text encoder (~112GB BF16), which
cannot both stay on one 80GB H100. Doing `text_encoder.to(cuda)` inside the
generation job and then `transformer.to(cuda)` exceeds the platform's job
timeout. Split it: this script loads only the 24B text encoder (48GB), encodes
all prompts, and saves a small CPU tensor dict. The generation job then only
moves the 32B transformer (64GB) to GPU.
"""
import argparse
import json
import os
import sys
import time

import torch
from transformers import AutoProcessor, Mistral3ForConditionalGeneration

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
BASE = os.path.join(REPO_ROOT, "tmp/output/20261111_045200_image_gen_baseline_flux-gemini")
CASES = os.path.join(BASE, "cases.json")
MODEL = os.path.join(REPO_ROOT, "tmp/models/black-forest-labs/FLUX.2-dev")
OUT = os.path.join(BASE, "flux2_prompt_embeds.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--max-sequence-length", type=int, default=512)
    args = ap.parse_args()

    cases = list(json.load(open(CASES, encoding="utf-8")).values())
    print(f"loading text encoder from {MODEL}/text_encoder", flush=True)
    te = Mistral3ForConditionalGeneration.from_pretrained(
        os.path.join(MODEL, "text_encoder"), torch_dtype=torch.bfloat16
    )
    print("moving text encoder to cuda...", flush=True)
    te.to("cuda")
    print("text encoder ready", flush=True)
    processor = AutoProcessor.from_pretrained(os.path.join(MODEL, "tokenizer"))

    # Reuse Flux2Pipeline's static embedding helper without loading the 32B DiT.
    from diffusers import Flux2Pipeline

    embeds = {}
    t0 = time.time()
    with torch.no_grad():
        for i, case in enumerate(cases, 1):
            emb, _ = Flux2Pipeline._get_mistral_3_small_prompt_embeds(
                text_encoder=te,
                tokenizer=processor,
                prompt=case["prompt"],
                device="cuda",
                max_sequence_length=args.max_sequence_length,
            )
            embeds[case["carousel_id"]] = emb.float().cpu()
            if i % 10 == 0:
                print(f"encoded {i}/{len(cases)} in {time.time()-t0:.1f}s", flush=True)
    torch.save(embeds, args.out + ".tmp")
    os.replace(args.out + ".tmp", args.out)
    print(f"wrote {args.out} ({len(embeds)} prompts, {os.path.getsize(args.out)/1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
