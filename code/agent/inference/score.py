#!/usr/bin/env python3
"""Thin glue to the reward entrypoint.

The three rewards are implemented in ``code/reward/score_carousel.py``. This module
only imports it and calls

    score_case(case, image_paths) -> {"ctr": {...}, "relevance": {...}, "badcase": {...}}

so this workstream never re-implements scoring.  If the file is not there yet,
``--no-rewards`` lets the generation run proceed and ``--score-only`` fills the
scores in later.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


def get_score_case():
    """Import score_case from code.reward.score_carousel. Raises ImportError with a readable message."""
    try:
        from code.reward.score_carousel import score_case
    except Exception as e:  # noqa: BLE001
        raise ImportError(
            f"cannot import code.reward.score_carousel.score_case: {e!r}. "
            "Run with --no-rewards for now, then `--score-only` once ready."
        ) from e
    if not callable(score_case):
        raise ImportError("code.reward.score_carousel.score_case is not callable")
    return score_case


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
