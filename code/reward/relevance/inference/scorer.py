"""Relevance scoring inference (CLIP-L/14 + LoRA, query x carousel)."""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any

from code.reward.relevance.model.relevance_rm import CLIP_NAME, build_model

REPO_ROOT = Path(__file__).resolve().parents[4]
OUTPUTS_DIR = REPO_ROOT / "tmp/output"
DEFAULT_RELEVANCE_CKPT = (
    OUTPUTS_DIR / "20261110_041953_relevance_clip_hard" / "runs" / "hard_neg" / "best.pt"
)
DEFAULT_RELEVANCE_CLIP = CLIP_NAME
MAX_IMAGES = 8

_REL_INIT_LOCK = threading.Lock()
_CLIP_INIT_LOCK = threading.Lock()
_CLIP_INFER_LOCK = threading.Lock()
_REL_CACHE: dict[tuple[str, str], dict] = {}

_PEFT_LIB_CANDIDATES = (
    Path("/mnt/local/localcache00/pylibs_peft"),
    REPO_ROOT / "tmp/env/pylibs/peft_py311",
)
_PEFT_READY = False


def _env_path(name: str, default: Path | str) -> Path:
    return Path(os.environ.get(name, str(default))).expanduser()


def _clip_device(preferred: str | None = None) -> str:
    return preferred or os.environ.get("SCORE_CLIP_DEVICE", "cpu")


def _torch_load(path: str | Path) -> dict:
    import torch

    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def _valid_image(path: str | Path) -> bool:
    p = Path(path)
    if not p.is_file() or p.stat().st_size < 1024:
        return False
    try:
        from PIL import Image

        with Image.open(p) as im:
            im.verify()
        return True
    except Exception:  # noqa: BLE001
        return False


def _load_rgb_images(paths: list[str]):
    from PIL import Image

    imgs = []
    for p in paths:
        with Image.open(p) as im:
            imgs.append(im.convert("RGB").copy())
    return imgs


def _resolve_path(raw: str | Path, *extra_bases: Path) -> Path:
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p
    for base in (REPO_ROOT, Path.cwd(), *extra_bases):
        cand = (base / p).resolve()
        if cand.exists():
            return cand
    return (REPO_ROOT / p).resolve()


def _clip_feature_tensor(out: Any):
    import torch

    if isinstance(out, torch.Tensor):
        return out
    pooled = getattr(out, "pooler_output", None)
    if isinstance(pooled, torch.Tensor):
        return pooled
    raise RuntimeError(
        f"unexpected CLIP feature output type: {type(out).__name__} "
        "(expected Tensor or BaseModelOutputWithPooling.pooler_output)"
    )


def _ensure_peft_libs() -> None:
    """Make `import peft` available without modifying the shared venv."""
    global _PEFT_READY
    if _PEFT_READY:
        return
    try:
        import peft  # noqa: F401
    except ModuleNotFoundError:
        extra = [p for p in os.environ.get("SCORE_PYLIBS", "").split(":") if p]
        for raw in (*extra, *map(str, _PEFT_LIB_CANDIDATES)):
            d = Path(raw)
            if (d / "peft").is_dir():
                sys.path.append(str(d))
                break
        import peft  # noqa: F401
    _PEFT_READY = True


def _load_relevance_state(ckpt: Path, device: str) -> dict:
    key = (str(ckpt), device)
    with _REL_INIT_LOCK:
        if key in _REL_CACHE:
            return _REL_CACHE[key]

        _ensure_peft_libs()
        ck = _torch_load(ckpt)
        args = ck.get("args") or {}
        clip_name = ck.get("clip_name") or DEFAULT_RELEVANCE_CLIP
        fusion_mode = ck.get("fusion_mode", "max")
        if fusion_mode != "max":
            raise RuntimeError(
                f"relevance fusion={fusion_mode!r} is not supported by score_carousel "
                "(only max-cos; pick a fusion=max ckpt)"
            )
        with _CLIP_INIT_LOCK:
            if device == "cpu":
                import torch

                torch.set_num_threads(min(16, os.cpu_count() or 8))
            model, processor, fusion = build_model(
                ck.get("mode", "lora"),
                device,
                clip_name,
                lora_r=int(args.get("lora_r", 16)),
                lora_alpha=int(args.get("lora_alpha", 32)),
                lora_dropout=float(args.get("lora_dropout", 0.05)),
                fusion_mode=ck.get("fusion_mode", "max"),
                fusion_hidden=int(args.get("fusion_hidden", 0)),
                fusion_dropout=float(args.get("fusion_dropout", 0.1)),
                fusion_heads=int(args.get("fusion_heads", 8)),
            )
        _missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        if ck["model"] and len(unexpected) == len(ck["model"]):
            raise RuntimeError(
                "relevance checkpoint weights did not match the model "
                f"(unexpected={len(unexpected)}/{len(ck['model'])}); "
                "check peft/transformers versions"
            )
        if ck.get("fusion"):
            fusion.load_state_dict(ck["fusion"])
        model.eval()
        fusion.eval()
        metrics = ck.get("metrics") or {}
        thresholds = metrics.get("thresholds")
        if not (isinstance(thresholds, (list, tuple)) and len(thresholds) == 3):
            raise RuntimeError("relevance ckpt has no 3-level thresholds")
        state_obj = {
            "model": model,
            "processor": processor,
            "fusion": fusion,
            "tau": float(ck.get("tau") or args.get("tau_init") or 0.07),
            "thresholds": [float(x) for x in thresholds],
            "device": device,
            "lock": threading.Lock(),
        }
        _REL_CACHE[key] = state_obj
        return state_obj


def score_relevance(
    case: dict,
    image_paths: list[str],
    *,
    ckpt: str | Path | None = None,
    device: str | None = None,
) -> dict:
    """query x carousel relevance: {"score": 0-1, "label": 高相关|中相关|低相关}."""
    ckpt = Path(ckpt) if ckpt else _env_path("SCORE_RELEVANCE_CKPT", DEFAULT_RELEVANCE_CKPT)
    device = _clip_device(device)

    if not ckpt.is_file():
        return {"score": None, "label": None, "error": f"relevance ckpt not found: {ckpt}"}
    paths = [str(_resolve_path(p)) for p in image_paths][:MAX_IMAGES]
    if not paths:
        return {"score": None, "label": None, "error": "no candidate images"}
    bad = [p for p in paths if not _valid_image(p)]
    if bad:
        return {"score": None, "label": None, "error": f"invalid image(s): {bad}"}

    product = case.get("product") or {}
    query = str(case.get("query") or "").strip()
    if not query:
        query = str(case.get("title") or product.get("name") or "").strip()
    if not query:
        return {"score": None, "label": None, "error": "case has no query/title for relevance"}

    try:
        st = _load_relevance_state(ckpt, device)
        import torch
        import torch.nn.functional as F

        with _CLIP_INFER_LOCK, st["lock"]:
            imgs = _load_rgb_images(paths)
            inputs = st["processor"](images=imgs, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                img = _clip_feature_tensor(st["model"].get_image_features(**inputs))
                img = F.normalize(img.float(), dim=-1)
                text = st["processor"](text=[query], return_tensors="pt", padding=True,
                                       truncation=True, max_length=64)
                text = {k: v.to(device) for k, v in text.items()}
                txt = _clip_feature_tensor(st["model"].get_text_features(**text))
                txt = F.normalize(txt.float(), dim=-1)
                max_cos = float((txt[0] @ img.T).max())

        low, mid, high = st["thresholds"]
        if max_cos >= high:
            label = "高相关"
        elif max_cos >= mid:
            label = "中相关"
        else:
            label = "低相关"
        score = float(torch.sigmoid(torch.tensor(max_cos / st["tau"])))
        return {"score": round(score, 4), "label": label}
    except Exception as e:  # noqa: BLE001
        return {"score": None, "label": None, "error": f"{type(e).__name__}: {e}"}
