#!/usr/bin/env python3
"""CTR RM v3.1 guard set: synthetic overlay text on generated no-text carousels (CPU, PIL).

For every source carousel (the "notext" renders of gen_textabl base and of a sample of gen_render_v1) write 7 variants:
  none                       the source images unchanged
  clean_{light,heavy,full}   the plan's own overlay phrases (quoted strings in the image prompt; fallback: case title)
  garbled_{light,heavy,full} the same strings with every letter replaced by a random letter of the same case
                             (digits / punctuation / spaces / length kept) -> same geometry, non-words
Levels (fixed font size / line count / placement; the realised text area is measured afterwards by OCR, buckets in
the evaluation use the measured area): light = 1 line, size 40, bottom (≈1–3% area); heavy = 2 lines, size 64, top
(≈5–12%); full = wrapped repeated text, size 72, filling the middle 55% of the height (≈25–45%).
White text with a black stroke (the common ad style). Same text, font, position and stroke for clean and garbled.
Output: <out>/manifest.json in the gen_feats.py item schema (key = ovl|<case>|<g>|<variant>), images under --img-root
(node-local disk). Then: gen_feats.py --items-from <out>/manifest.json --out-dir <out>.

  python make_overlay_set.py --out tmp/benchmark/carousel_reward/20261001_20261030_feed/ctr_v3/gen_overlay_v1 --n-render 400
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[3]
FEED = REPO / "tmp/benchmark/carousel_reward/20261001_20261030_feed"
EVAL = REPO / "outputs/20261201_085530_imgctr_step640_vs_base_gpu_eval"
FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
         str(REPO / ".venv/lib/python3.11/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans-Bold.ttf")]
# CLIP's processor resizes the short side to 224 and center-crops 224x224, i.e. it only sees rows 0.214–0.786 of a
# 9:16 image (found in the 20261202 rehearsal: overlays at y=0.82 / 0.07 were invisible to the image branch).
# Text is therefore placed inside that window; "light_edge" keeps one bottom-band variant to measure the OCR-only path.
LEVELS = {"light": {"size": 40, "lines": 1, "y": 0.66, "fill": False},
          "heavy": {"size": 64, "lines": 2, "y": 0.26, "fill": False},
          "full": {"size": 72, "lines": 99, "y": 0.22, "fill": True},
          "light_edge": {"size": 40, "lines": 1, "y": 0.86, "fill": False}}
W, H = 768, 1344
QUOTE = re.compile(r"['\"“‘]([^'\"”’]{3,80})['\"”’]")


def font(size):
    for f in FONTS:
        if os.path.isfile(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size=size)


def garble(s, rng):
    out = []
    for ch in s:
        if ch.isalpha() and ch.isascii():
            c = rng.choice("abcdefghijklmnopqrstuvwxyz")
            out.append(c.upper() if ch.isupper() else c)
        else:
            out.append(ch)
    return "".join(out)


def wrap(words, fnt, maxw, draw):
    lines, cur = [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=fnt) <= maxw or not cur:
            cur = t
        else:
            lines.append(cur); cur = w
    if cur:
        lines.append(cur)
    return lines


def layout(text, level, draw):
    cfg = LEVELS[level]
    fnt = font(cfg["size"])
    words = text.split()
    if cfg["fill"]:
        words = (words * 40)[:400]
    lines = wrap(words, fnt, 0.88 * W, draw)
    lh = int(cfg["size"] * 1.25)
    max_lines = int(0.55 * H / lh) if cfg["fill"] else cfg["lines"]   # full: rows 0.22–0.77 = inside the crop
    return fnt, lines[:max_lines], lh


def render(src, dst, lines_by_level, level, garbled, rng_seed):
    im = Image.open(src).convert("RGB").resize((W, H), Image.BICUBIC)
    d = ImageDraw.Draw(im)
    fnt, lines, lh = lines_by_level[level]
    if garbled:
        rng = random.Random(rng_seed)
        lines = [garble(x, rng) for x in lines]
    y = int(LEVELS[level]["y"] * H)
    sw = max(2, LEVELS[level]["size"] // 12)
    for ln in lines:
        w = d.textlength(ln, font=fnt)
        d.text(((W - w) / 2, y), ln, font=fnt, fill=(255, 255, 255), stroke_width=sw, stroke_fill=(0, 0, 0))
        y += lh
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    im.save(dst, "JPEG", quality=95)


def phrases(prompts, fallback):
    ph = []
    for p in prompts:
        q = [m.strip() for m in QUOTE.findall(p or "")]
        ph.append(" ".join(q) if q else "")
    return [x or fallback or "Limited time offer shop now" for x in ph]


def sources(n_render, seed):
    cases = {str(v["carousel_id"]): v for v in json.load(open(FEED / "image_gen_baseline/cases.json")).values()}
    out = []
    for line in open(EVAL / "base/samples.jsonl"):
        r = json.loads(line)
        if not (r.get("complete") and r.get("abl_complete")):
            continue
        c = cases.get(r["case_id"], {})
        out.append({"src": "textabl", "case": r["case_id"], "g": r["g"],
                    "images": [str(EVAL / p) for p in r["abl_images"]],
                    "phr": phrases(r.get("prompts") or [], (c.get("overlay_text") or c.get("title") or "").strip())})
    rm = json.load(open(FEED / "ctr_v3/gen_render_v1/render_manifest.json"))
    jobs = {(j["carousel_id"], j["key"]): j for j in rm["jobs"]}
    rnd = [it for it in rm["items"] if it["variant"] == "notext"]
    random.Random(seed).shuffle(rnd)
    for it in rnd[:n_render]:
        cid = it["carousel_id"]
        imgs, prs = [], []
        for p in it["images"]:
            key = os.path.basename(p).replace("_notext_s0.png", "")
            loc = p if os.path.isfile(p) else str(FEED / "ctr_v3/gen_render_v1/renders_jpg" / cid / os.path.basename(p).replace(".png", ".jpg"))
            imgs.append(loc)
            prs.append((jobs.get((cid, key)) or {}).get("prompt", ""))
        if all(os.path.isfile(x) for x in imgs):
            out.append({"src": "render", "case": cid, "g": 0, "images": imgs, "phr": phrases(prs, "")})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--img-root", default="/mnt/local/localcache00/ctr_v31_overlay")
    ap.add_argument("--n-render", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261202)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    srcs = sources(a.n_render, a.seed)
    items, probe = [], ImageDraw.Draw(Image.new("RGB", (W, H)))
    for si, s in enumerate(srcs):
        base = f"ovl|{s['src']}:{s['case']}|{s['g']}"
        items.append({"key": base + "|none", "tag": "ovl_" + s["src"], "case_id": s["case"], "carousel_id": s["case"],
                      "g": s["g"], "variant": "none", "images": s["images"], "rl_ctr": None})
        for lv in LEVELS:
            lines_by_level = {}
            for gb in (False, True):
                paths = []
                for j, src in enumerate(s["images"]):
                    lbl = layout(s["phr"][min(j, len(s["phr"]) - 1)], lv, probe)
                    dst = os.path.join(a.img_root, s["src"], s["case"], f"g{s['g']}_img{j}_{'garbled' if gb else 'clean'}_{lv}.jpg")
                    render(src, dst, {lv: lbl}, lv, gb, hash((a.seed, si, j, lv)) & 0xFFFFFFFF)
                    paths.append(dst)
                items.append({"key": f"{base}|{'garbled' if gb else 'clean'}_{lv}", "tag": "ovl_" + s["src"],
                              "case_id": s["case"], "carousel_id": s["case"], "g": s["g"],
                              "variant": f"{'garbled' if gb else 'clean'}_{lv}", "images": paths, "rl_ctr": None})
        if si % 100 == 0:
            print("overlay", si, len(srcs), flush=True)
    json.dump(items, open(os.path.join(a.out, "manifest.json"), "w"), indent=0)
    json.dump({"items": items, "n_sources": len(srcs), "levels": LEVELS, "img_root": a.img_root, "seed": a.seed},
              open(os.path.join(a.out, "overlay_manifest.json"), "w"), indent=0)
    print("OVERLAY_DONE", len(srcs), len(items), flush=True)


if __name__ == "__main__":
    main()
