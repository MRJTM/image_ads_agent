#!/usr/bin/env python3
"""Normalize badcase result files to the user-facing schema.

- badcase_list -> Chinese type names (what the page / humans read)
- badcase_codes -> taxonomy codes (what evaluate.py compares)
- reason -> taxonomy codes replaced with Chinese names

Works on both the final <backend>.json and the append-only <backend>.jsonl.

Usage:
  python3 -m code.reward.badcase.inference.normalize_results path/to/deepseek.json
  python3 -m code.reward.badcase.inference.normalize_results path/to/*.jsonl
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from code.reward.badcase.inference.rubric import humanize_reason, normalize_types, type_names


def normalize_record(rec: dict) -> dict:
    codes = rec.get("badcase_codes") or normalize_types(rec.get("badcase_list") or [])
    names = type_names(codes)
    rec["badcase_codes"] = codes
    rec["badcase_list"] = names
    rec["badcase_names"] = names
    if rec.get("reason"):
        rec["reason"] = humanize_reason(rec["reason"])
    return rec


def normalize_file(path: Path) -> int:
    n = 0
    if path.suffix == ".jsonl":
        lines = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = normalize_record(json.loads(line))
                lines.append(json.dumps(rec, ensure_ascii=False))
                n += 1
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        os.replace(tmp, path)
        return n

    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if isinstance(doc, dict) and isinstance(doc.get("items"), list):
        doc["items"] = [normalize_record(r) for r in doc["items"]]
        n = len(doc["items"])
    elif isinstance(doc, list):
        doc = [normalize_record(r) for r in doc]
        n = len(doc)
    else:
        doc = normalize_record(doc)
        n = 1
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    return n


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for arg in sys.argv[1:]:
        p = Path(arg)
        if p.exists():
            print(f"{p}: normalized {normalize_file(p)} records")
        else:
            print(f"{p}: not found")
