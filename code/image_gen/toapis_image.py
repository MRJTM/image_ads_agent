#!/usr/bin/env python3
"""Minimal ToAPIs image client with reference-image support.

The relay's image endpoint is asynchronous:
  POST /v1/images/generations -> {id, status}
  GET  /v1/images/generations/{id} -> completed + result.data[i].url

Usage:
  python3 toapis_image.py --model gpt-image-2.6-sunburst-official \
    --prompt "..." --out /abs/path.png --size 9:16 --resolution 1k \
    --ref https://... --ref https://...
"""
import argparse
import json
import os
import subprocess
import sys
import time

API_KEY = os.environ.get("TOAPIS_API_KEY")
BASE = os.environ.get("TOAPIS_API_BASE", "https://toapis.com/v1")


def curl_json(url, payload=None, timeout=180, retries=4):
    for attempt in range(retries):
        args = ["curl", "-s", "-m", str(timeout), url, "-H", "Content-Type: application/json"]
        if API_KEY:
            args += ["-H", f"Authorization: Bearer {API_KEY}"]
        if payload is not None:
            args += ["-d", json.dumps(payload)]
        try:
            r = subprocess.run(args, capture_output=True, text=True, timeout=timeout + 10)
            if r.returncode == 0 and r.stdout.strip():
                return json.loads(r.stdout)
        except Exception:
            pass
        time.sleep(3 * (attempt + 1))
    return None


def curl_download(url, outpath, timeout=180, retries=4):
    for attempt in range(retries):
        try:
            # No User-Agent: files.toapis.com rejects some UA strings.
            r = subprocess.run(
                ["curl", "-s", "-L", "-m", str(timeout), url, "-o", outpath],
                capture_output=True, timeout=timeout + 10,
            )
            if r.returncode == 0 and os.path.exists(outpath) and os.path.getsize(outpath) > 5000:
                return True
        except Exception:
            pass
        time.sleep(3)
    return False


def generate(prompt, outfile, model, size="9:16", resolution="1k",
             reference_images=None, poll_interval=6, max_polls=80):
    if not API_KEY:
        return False, "TOAPIS_API_KEY not set"
    if os.path.exists(outfile) and os.path.getsize(outfile) > 5000:
        return True, f"SKIP existing {outfile}"
    payload = {"model": model, "prompt": prompt, "n": 1, "size": size}
    if model.startswith("gpt-image"):
        payload["resolution"] = resolution
    if reference_images:
        payload["reference_images"] = list(reference_images)
    resp = curl_json(f"{BASE}/images/generations", payload)
    if not resp or "id" not in resp:
        err = resp.get("error", {}).get("message", "?") if isinstance(resp, dict) else str(resp)[:300]
        return False, f"create failed: {err}"
    task_id = resp["id"]
    urls = []
    for _ in range(max_polls):
        time.sleep(poll_interval)
        r = curl_json(f"{BASE}/images/generations/{task_id}", retries=2)
        if not r:
            continue
        status = r.get("status", "")
        if status in ("completed", "succeeded"):
            try:
                urls = [d["url"] for d in r["result"]["data"] if d.get("url")]
            except (KeyError, IndexError, TypeError):
                pass
            break
        if status in ("failed", "error", "cancelled"):
            err = r.get("error")
            if isinstance(err, dict):
                err = err.get("message", "?")
            return False, f"task failed ({task_id}): {err}"
    if not urls:
        return False, f"poll timeout ({task_id})"
    os.makedirs(os.path.dirname(os.path.abspath(outfile)) or ".", exist_ok=True)
    if not curl_download(urls[0], outfile):
        return False, f"download failed ({urls[0]})"
    return True, f"OK {outfile} ({os.path.getsize(outfile)} bytes)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="9:16")
    ap.add_argument("--resolution", default="1k")
    ap.add_argument("--ref", action="append", default=[])
    args = ap.parse_args()
    ok, info = generate(args.prompt, args.out, args.model, args.size,
                        args.resolution, args.ref)
    print(info)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
