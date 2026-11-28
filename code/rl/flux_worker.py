#!/usr/bin/env python3
"""FLUX-3-klein generation worker (one long-lived process on one GPU).

The RL parent process must keep transformers 4.57.6 (Qwen3-VL), while FLUX-3
needs the transformers 5.22.2 + diffusers 0.42.1 overlay.  Those cannot coexist
in one interpreter, so the generator runs here as a JSON-lines subprocess.

Protocol (stdout, one JSON object per line):
  {"ok": true, "ready": true, ...}                     on startup
  {"id": ..., "ok": ..., "error": ..., "seconds": ...} for each request
Requests (stdin):
  {"id": 0, "prompt": "...", "refs": ["/abs/r0.jpg"], "out": "/tmp/x.png", "seed": 1}
  {"cmd": "quit"}
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("FLUX_MODEL", "flux-3-klein"))
    ap.add_argument("--pylibs", default=os.environ.get("KLEIN_PYLIBS", ""))
    ap.add_argument("--steps", type=int, default=0)
    args = ap.parse_args()

    # The venv's torch is a pre-cxx11-ABI build, while torch_c_dlpack_ext's
    # prebuilt .so is cxx11; tvm_ffi's ctypes.CDLL then raises OSError (not the
    # ImportError/AttributeError it handles), which aborts the diffusers import.
    # The dlpack exchange API is only an allocator optimisation, so skip it.
    os.environ.setdefault("TVM_FFI_DISABLE_TORCH_C_DLPACK", "1")

    repo = os.environ.get("GRPO_REPO_ROOT") or _repo_root()
    agent_dir = os.path.join(repo, "code", "agent")
    if agent_dir not in sys.path:
        sys.path.insert(0, agent_dir)

    # Logs from generate.py go to stdout by default; keep stdout clean for the
    # protocol so the parent can parse JSON lines.
    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    try:
        import generate  # noqa: F401  (overlay must be importable)
        if args.pylibs and os.path.isdir(args.pylibs) and args.pylibs not in sys.path:
            # generate._load_klein also does this; harmless if already present.
            print(f"[flux_worker] pylibs={args.pylibs}", flush=True)
        gen = generate.create_generator(
            args.model, steps=args.steps if args.steps > 0 else None)
    except Exception as e:  # noqa: BLE001
        print(f"[flux_worker] FATAL init: {e!r}", flush=True)
        real_stdout.write(json.dumps({"ok": False, "ready": False,
                                      "error": repr(e)[:2000]}) + "\n")
        real_stdout.flush()
        return 2
    finally:
        sys.stdout = real_stdout

    real_stdout.write(json.dumps({"ok": True, "ready": True, "model": args.model}) + "\n")
    real_stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as e:  # noqa: BLE001
            real_stdout.write(json.dumps({"ok": False, "error": f"bad json: {e!r}"}) + "\n")
            real_stdout.flush()
            continue
        if req.get("cmd") == "quit":
            break
        rid = req.get("id")
        try:
            res = gen.generate(
                req["prompt"], req.get("refs") or [], req["out"], int(req["seed"]))
        except Exception as e:  # noqa: BLE001
            res = {"ok": False, "error": repr(e)[:2000], "seconds": 0.0}
        res["id"] = rid
        real_stdout.write(json.dumps(res, ensure_ascii=False) + "\n")
        real_stdout.flush()

    try:
        gen.close()
    except Exception:  # noqa: BLE001
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())