#!/usr/bin/env python3
"""Thin glue to T2's reward entrypoint.

The three rewards are implemented by another workstream in
``code/reward/score_carousel.py`` (T2).  This module only imports it and calls

    score_case(case, image_paths) -> {"ctr": {...}, "relevance": {...}, "badcase": {...}}

so this workstream never re-implements scoring.  If the file is not there yet,
``--no-rewards`` lets the generation run proceed and ``--score-only`` fills the
scores in later.
"""
from __future__ import annotations

import importlib
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REWARD_DIR = os.path.join(REPO_ROOT, "code/reward")


def _ensure_paths() -> None:
    # score_carousel.py may import its siblings as flat modules (`from rubric
    # import ...` / `from dataset import ...`), so expose reward/, badcase/
    # and ctr/ the same way the existing reward scripts do.
    for p in (REWARD_DIR,
              os.path.join(REWARD_DIR, "badcase"),
              os.path.join(REWARD_DIR, "ctr")):
        if p not in sys.path:
            sys.path.insert(0, p)


def get_score_case():
    """Import T2's score_case. Raises ImportError with a readable message."""
    _ensure_paths()
    try:
        mod = importlib.import_module("score_carousel")
    except Exception as e:  # noqa: BLE001
        raise ImportError(
            f"cannot import code/reward/score_carousel.py: {e!r}. "
            "Run with --no-rewards for now, then `--score-only` once T2 lands."
        ) from e
    fn = getattr(mod, "score_case", None)
    if not callable(fn):
        raise ImportError("code/reward/score_carousel.py has no callable `score_case`")
    return fn


def score_case_safe(case: Dict[str, Any],
                    image_paths: List[str]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Call T2's scorer without killing the run. Returns (rewards, error)."""
    try:
        fn = get_score_case()
        rewards = fn(case, [str(p) for p in image_paths])
        if not isinstance(rewards, dict):
            raise TypeError(f"score_case returned {type(rewards).__name__}, expected dict")
        return rewards, None
    except Exception as e:  # noqa: BLE001
        return None, repr(e)[:1000]


def rewards_available() -> bool:
    try:
        get_score_case()
        return True
    except Exception:  # noqa: BLE001
        return False
