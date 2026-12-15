#!/usr/bin/env python3
"""Run badcase evaluation on the single-image generation comparison set.

Examples:
  # DeepSeek flash API (parallel)
  python3 -m code.reward.badcase.inference.run_eval --backend deepseek --workers 8

  # Gemini 3.6 flash API (judge / reference)
  python3 -m code.reward.badcase.inference.run_eval --backend gemini --workers 8

  # Self-deployed Qwen3.8-27B on a GPU worker
  python3 -m code.reward.badcase.inference.run_eval --backend qwen --limit 1
  python3 -m code.reward.badcase.inference.run_eval --backend qwen

Outputs (default):
  tmp/output/20261111_045200_image_gen_baseline_flux-gemini/badcase_eval/<backend>.json
  .../<backend>.jsonl        # append-only, used for resume
"""

from __future__ import annotations

import argparse
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from code.reward.badcase.inference.backends import make_backend

REPO_ROOT = Path(__file__).resolve().parents[4]
IMAGE_GEN_BASE = REPO_ROOT / "tmp/output/20261111_045200_image_gen_baseline_flux-gemini"
CASES_JSON = IMAGE_GEN_BASE / "cases.json"
OUTPUTS_DIR = IMAGE_GEN_BASE / "outputs"
DEFAULT_OUT_DIR = IMAGE_GEN_BASE / "badcase_eval"

DEFAULT_GEN_MODELS = [
    "original",
    "gpt_image_2_6_sunburst",
    "nano_banana_2_1",
    "minimax_h3_image",
    "qwen_image_2_1",
    "qwen_image_edit_2511",
    "flux_3_klein",
    "flux_2_dev",
]


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _valid_image(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1024:
        return False
    try:
        from PIL import Image
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:  # noqa: BLE001
        return False


def load_samples(
    gen_models: list[str],
    limit: int = 0,
    case_ids: set[str] | None = None,
    shard_index: int = 0,
    shard_count: int = 1,
) -> list[dict]:
    with open(CASES_JSON, encoding="utf-8") as f:
        cases = json.load(f)
    samples: list[dict] = []
    for url, c in cases.items():
        cid = str(c.get("carousel_id") or "")
        if not cid:
            continue
        if case_ids and cid not in case_ids:
            continue
        refs = []
        for r in c.get("reference_images") or []:
            p = r.get("local_path")
            if p:
                ap = REPO_ROOT / p
                if _valid_image(ap):
                    refs.append(str(ap))
        ref_fallback = None
        if not refs:
            # Corrupt/1x1 url_parse images: fall back to the original carousel
            # first image so the judge still gets a visual reference.
            orig = IMAGE_GEN_BASE / "images" / cid / "carousel_0.jpg"
            if _valid_image(orig):
                refs = [str(orig)]
                ref_fallback = "original_carousel_first_image"
        product = c.get("product") or {}
        meta = {
            "title": c.get("title"),
            "query": c.get("query"),
            "query_label": c.get("query_label"),
            "prompt": c.get("prompt"),
            "overlay_text": c.get("overlay_text"),
            "ref_quality": c.get("ref_quality"),
            "ref_fallback": ref_fallback,
            "url": url,
            "final_url": c.get("final_url"),
            "l2": c.get("l2"),
            "l3": c.get("l3"),
            "l4": c.get("l4"),
        }
        for gm in gen_models:
            if gm == "original":
                cand = IMAGE_GEN_BASE / "images" / cid / "carousel_0.jpg"
            else:
                cand = OUTPUTS_DIR / cid / f"{gm}.png"
            if not _valid_image(cand):
                continue
            samples.append({
                "key": f"{cid}:{gm}",
                "carousel_id": cid,
                "gen_model": gm,
                "product": product,
                "meta": meta,
                "ref_images": refs,
                "candidate_image": str(cand),
            })
    samples.sort(key=lambda s: (s["carousel_id"], s["gen_model"]))
    if shard_count and shard_count > 1:
        samples = samples[shard_index::shard_count]
    if limit and limit > 0:
        samples = samples[:limit]
    return samples


def load_done(jsonl_path: Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if not jsonl_path.exists():
        return done
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            key = rec.get("key")
            if key and not rec.get("error"):
                done[key] = rec
    return done


def write_final(out_path: Path, meta: dict, records: dict[str, dict]) -> None:
    items = sorted(records.values(), key=lambda r: (r.get("carousel_id", ""), r.get("gen_model", "")))
    doc = {"meta": meta, "items": items}
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    os.replace(tmp, out_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Badcase evaluation inference")
    ap.add_argument("--backend", required=True, choices=["deepseek", "gemini", "qwen"])
    ap.add_argument("--gen-models", default=",".join(DEFAULT_GEN_MODELS),
                    help="comma-separated generation model keys")
    ap.add_argument("--limit", type=int, default=0, help="only run the first N pending samples")
    ap.add_argument("--case-ids", default="", help="comma-separated carousel ids")
    ap.add_argument("--shard-index", type=int, default=0, help="shard index for multi-GPU runs")
    ap.add_argument("--shard-count", type=int, default=1, help="number of shards")
    ap.add_argument("--workers", type=int, default=8, help="API concurrency (qwen is forced to 1)")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--out-name", default="", help="output file stem (default: backend)")
    ap.add_argument("--force", action="store_true", help="re-run items already in the jsonl")
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--dry-run", action="store_true")

    # API options
    ap.add_argument("--model", default="", help="override backend model id")
    ap.add_argument("--base-url", default="", help="override ToAPIs base URL")
    ap.add_argument("--max-tokens", type=int, default=5000)

    # Qwen options
    ap.add_argument("--qwen-model", default="", help="local Qwen model path")
    ap.add_argument("--max-new-tokens", type=int, default=1200)
    ap.add_argument("--thinking", default="off", choices=["off", "low", "medium", "xhigh"])
    ap.add_argument("--attn-impl", default="", help="sdpa | flash_attention_2")
    ap.add_argument("--device", default="cuda:0")

    # Image options
    ap.add_argument("--image-max-edge", type=int, default=1280)
    ap.add_argument("--image-quality", type=int, default=85)

    args = ap.parse_args()

    gen_models = [x.strip() for x in args.gen_models.split(",") if x.strip()]
    case_ids = {x.strip() for x in args.case_ids.split(",") if x.strip()} or None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_name or args.backend
    out_path = out_dir / f"{stem}.json"
    jsonl_path = out_dir / f"{stem}.jsonl"

    samples = load_samples(
        gen_models, args.limit, case_ids, args.shard_index, args.shard_count
    )
    done = load_done(jsonl_path)
    if not args.force:
        samples = [s for s in samples if s["key"] not in done]
    if args.shuffle:
        random.Random(42).shuffle(samples)

    print(
        f"[{args.backend}] pending={len(samples)} done={len(done)} "
        f"gen_models={gen_models} out={out_path}",
        flush=True,
    )
    if args.dry_run or not samples:
        return

    backend_kwargs: dict = {}
    if args.backend in {"deepseek", "gemini"}:
        backend_kwargs = dict(
            model=args.model or None,
            base_url=args.base_url or None,
            max_tokens=args.max_tokens,
            image_max_edge=args.image_max_edge,
        )
    else:
        backend_kwargs = dict(
            model_path=args.qwen_model or None,
            max_new_tokens=args.max_new_tokens,
            image_max_edge=args.image_max_edge,
            attn_implementation=args.attn_impl or None,
            thinking=args.thinking,
            device=args.device,
        )

    backend = make_backend(args.backend, **backend_kwargs)
    model_name = getattr(backend, "model_name", None)
    if not isinstance(model_name, str):
        m = getattr(backend, "model", None)
        model_name = m if isinstance(m, str) else args.backend
    workers = 1 if args.backend == "qwen" else max(1, args.workers)
    lock = threading.Lock()
    records: dict[str, dict] = dict(done)
    t_start = time.time()
    n_ok = n_err = 0

    def run_one(sample: dict) -> dict:
        t0 = time.time()
        rec = {
            "key": sample["key"],
            "carousel_id": sample["carousel_id"],
            "gen_model": sample["gen_model"],
            "backend": args.backend,
            "model": model_name,
            "product_name": (sample.get("product") or {}).get("name"),
            "elapsed_sec": None,
            "error": None,
        }
        try:
            parsed = backend.evaluate(sample)
            rec.update({
                "badcase_list": parsed["badcase_list"],
                "badcase_codes": parsed.get("badcase_codes") or [],
                "extreme": parsed["extreme"],
                "score": parsed["score"],
                "model_score": parsed.get("model_score"),
                "score_rule_adjusted": parsed.get("score_rule_adjusted"),
                "reason": parsed["reason"],
                "evidence": parsed.get("evidence") or [],
                "usage": parsed.get("usage") or {},
            })
        except Exception as e:  # noqa: BLE001
            rec.update({
                "badcase_list": [],
                "badcase_codes": [],
                "extreme": False,
                "score": None,
                "model_score": None,
                "reason": "",
                "evidence": [],
                "error": f"{type(e).__name__}: {e}"[:800],
                # Keep what the model actually said; without this a parse
                # failure is un-debuggable after the process exits.
                "raw_output": (getattr(e, "raw_text", "") or "")[:8000],
                "hit_max_tokens": getattr(e, "hit_max_tokens", None),
            })
            print(
                f"[{args.backend}] PARSE_FAIL {rec['key']} "
                f"hit_max={rec['hit_max_tokens']} raw={rec['raw_output'][:400]!r}",
                flush=True,
            )
        rec["elapsed_sec"] = round(time.time() - t0, 2)
        return rec

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(run_one, s): s for s in samples}
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            with lock:
                records[rec["key"]] = rec
                with open(jsonl_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if rec["error"]:
                    n_err += 1
                else:
                    n_ok += 1
                if i % 10 == 0 or i == len(samples):
                    elapsed = time.time() - t_start
                    rate = i / elapsed if elapsed else 0
                    print(
                        f"[{args.backend}] {i}/{len(samples)} ok={n_ok} err={n_err} "
                        f"{rate:.2f} it/s last={rec['key']}",
                        flush=True,
                    )

    meta = {
        "backend": args.backend,
        "model": model_name,
        "generated_at": _now(),
        "rubric_version": "2026-11-05",
        "gen_models": gen_models,
        "n_items": len(records),
        "n_ok": sum(1 for r in records.values() if not r.get("error")),
        "n_error": sum(1 for r in records.values() if r.get("error")),
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    write_final(out_path, meta, records)
    print(f"[{args.backend}] wrote {out_path} ({meta['n_ok']} ok, {meta['n_error']} error)", flush=True)


if __name__ == "__main__":
    main()
