#!/usr/bin/env python3
"""Merge Qwen shard outputs (qwen1280/shard*/qwen.json) into one result file.

Usage:
  python3 -m code.reward.badcase.inference.merge_shards <shard_root> [--out <path>]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

from code.reward.badcase.inference.normalize_results import normalize_record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    root = Path(args.root)
    records: dict[str, dict] = {}
    metas = []
    for p in sorted(glob.glob(str(root / "shard*" / "qwen.json"))):
        with open(p, encoding="utf-8") as f:
            doc = json.load(f)
        metas.append(doc.get("meta") or {})
        for it in doc.get("items") or []:
            key = it.get("key")
            if not key:
                continue
            if it.get("error") and key in records and not records[key].get("error"):
                continue
            records[key] = it
    items = [normalize_record(r) for r in records.values() if not r.get("error")]
    items.sort(key=lambda r: (r.get("carousel_id", ""), r.get("gen_model", "")))
    out = Path(args.out) if args.out else root / "qwen.json"
    meta = {
        "backend": "qwen",
        "model": metas[0].get("model") if metas else "",
        "generated_at": metas[0].get("generated_at") if metas else "",
        "rubric_version": "2026-11-05",
        "n_items": len(records),
        "n_ok": len(items),
        "n_error": len(records) - len(items),
        "shards": len(metas),
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "items": items}, f, ensure_ascii=False, indent=1)
    jsonl = out.with_suffix(".jsonl")
    with open(jsonl, "w", encoding="utf-8") as f:
        for r in items:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"merged {len(items)} ok / {len(records)} records from {len(metas)} shards -> {out}")


if __name__ == "__main__":
    main()
