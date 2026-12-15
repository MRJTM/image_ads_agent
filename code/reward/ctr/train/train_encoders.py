#!/usr/bin/env python3
"""Text-encoder smoke entry (moved verbatim from ``model/encoders.py``'s ``__main__``).

Constructs a registered frozen encoder, encodes a couple of sample texts and prints
the output shape and per-row L2 norms.  Not a training loop; kept out of ``model/``
so that model modules carry no CLI side effects.

  python -m code.reward.ctr.train.train_encoders --encoder E0
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.model.encoders import build_encoder  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="E0")
    ap.add_argument("--base-encoder", default=None)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--texts", nargs="+", default=["a dog wearing a muzzle", "中文本地化广告文案测试"])
    a = ap.parse_args()
    enc = build_encoder(a.encoder, a.base_encoder, threads=a.threads)
    v = enc.encode(a.texts)
    print(f"{a.encoder} dim={v.shape} norms={np.linalg.norm(v, axis=1)}")


if __name__ == "__main__":
    main()
