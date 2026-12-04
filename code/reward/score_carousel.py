#!/usr/bin/env python3
"""三路 reward 的统一打分入口（agent baseline）。

对外只有一个函数：

    score_case(case, image_paths, *, judge="qwen27b") -> dict

    case       : cases.json 的一条（carousel_id / query / product /
                 reference_images / title ...）；也接受 T1 落盘的 <cid>.json
    image_paths: 按 img1, img2, ... 顺序排列的生成图绝对路径
    返回        : {"ctr": {...}, "relevance": {...}, "badcase": {...}}

三路：
  badcase   Qwen3.8-27B 逐图审核（code/reward/badcase），输出
            score / codes / per_image / reason，per_image 精确到 img1/img2
  ctr       code/reward/ctr 的 within-ad pairwise reward model（同广告内相对分）
  relevance code/reward/relevance 的 CLIP-L/14 LoRA（query × 图集）

CLI：
  # 单条（T1 的 <cid>.json + 图片目录）
  python3 code/reward/score_carousel.py \
      --case-json <agent_baseline/<run>/<cid>.json> --images <agent_baseline/<run>/<cid>>

  # 批量回填 rewards 字段（已有 rewards 的 case 默认跳过，--force 重打）
  python3 code/reward/score_carousel.py --run-dir <agent_baseline/<run>> --workers 2

环境变量（全部有默认值）：
  QWEN27B_MODEL / BADCASE_QWEN_MODEL   27B 权重目录（默认 /mnt/local/localcache00/qwen38）
  SCORE_QWEN_DEVICE                    27B 所在卡（默认 cuda:1；WORKER_INFO 约定 GPU1）
  SCORE_CLIP_DEVICE                    ctr/relevance 的 CLIP 卡（默认 cpu，避免和出图/27B 抢显存）
  SCORE_CTR_CKPT / SCORE_RELEVANCE_CKPT / SCORE_HF_HOME

注意：ctr 分只在同一广告内可比，不能跨广告比较；它不是 pCTR。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# transformers 在 import 时读取 HF_HOME；这里先设默认值（调用方可用环境变量覆盖）。
DEFAULT_HF_HOME = "/mnt/bn/genai-global-apply-ml/zhijie/hf_cache"
os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# 27B 判分必须走 torch reference kernel；fla 0.2.2 会退化出重复词。
# 统一入口强制 0（A/B 实验请直接用 badcase/backends.py，不走本文件）。
if os.environ.get("SCORE_ALLOW_QWEN_FAST_PATH") != "1":
    os.environ["QWEN_FAST_PATH"] = "0"

REPO_ROOT = Path(__file__).resolve().parents[2]
REWARD_DIR = Path(__file__).resolve().parent
BASE = REPO_ROOT / "tmp/benchmark/carousel_reward/20261001_20261030_feed"
IMAGE_GEN_BASE = BASE / "image_gen_baseline"
DEFAULT_CASES_JSON = IMAGE_GEN_BASE / "cases.json"
OUTPUTS_DIR = REPO_ROOT / "outputs"

# ---------------------------------------------------------------------------
# 选定的训练产物（README「三路 reward 统一入口」一节有指标与口径）
# ---------------------------------------------------------------------------
# CTR：big2_v1_pool（val AUC 0.7244 / acc 0.6265，pool + concat，L/14 768-d 特征）
DEFAULT_CTR_RUN = "20261104_120012_big2_v1_pool"
DEFAULT_CTR_CKPT = OUTPUTS_DIR / DEFAULT_CTR_RUN / "ckpt.pt"
DEFAULT_CTR_CLIP = "openai/clip-vit-large-patch14"

# Relevance：hard_neg（最新 hard-mining run 里多图 acc 最优：0.6848，+1.39pp vs control）
DEFAULT_RELEVANCE_CKPT = (
    OUTPUTS_DIR / "20261110_041953_relevance_clip_hard" / "runs" / "hard_neg" / "best.pt"
)
DEFAULT_RELEVANCE_CLIP = "openai/clip-vit-large-patch14"

DEFAULT_QWEN27B_MODEL = os.environ.get(
    "QWEN27B_MODEL",
    os.environ.get("BADCASE_QWEN_MODEL", "/mnt/local/localcache00/qwen38"),
)
DEFAULT_QWEN_MAX_NEW_TOKENS = 1400

FEED_QUERY_TOKEN = "[FEED]"
MAX_IMAGES = 8

# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def _env_path(name: str, default: Path | str) -> Path:
    return Path(os.environ.get(name, str(default))).expanduser()


def _torch_load(path: str | Path) -> dict:
    import torch

    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:  # torch < 2.0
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
    """Load images and close the file handles (long batch runs hit fd limits)."""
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


def _natural_key(p: str | Path) -> tuple[int, str]:
    name = Path(p).stem.lower()
    m = re.search(r"(\d+)", name)
    return (int(m.group(1)) if m else 9999, name)


def _atomic_write_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, p)


def _import_badcase():
    d = str(REWARD_DIR / "badcase")
    if d not in sys.path:
        sys.path.insert(0, d)
    import backends  # noqa: F401  (dir added above)

    return backends


def _import_ctr():
    d = str(REWARD_DIR / "ctr")
    if d not in sys.path:
        sys.path.insert(0, d)
    import infer as ctr_infer  # noqa: F401

    return ctr_infer


# ---------------------------------------------------------------------------
# badcase：Qwen3.8-27B 逐图审核
# ---------------------------------------------------------------------------

_QWEN_INIT_LOCK = threading.Lock()
_QWEN_INFER_LOCK = threading.Lock()
_QWEN_BACKENDS: dict[tuple[str, str, int, int], Any] = {}


def _qwen_device(preferred: str) -> str:
    """Validate the requested 27B card without silently moving it.

    A 53GB bf16 model must not fall back onto the generation GPU by accident;
    if the requested card is not visible we keep it and let QwenBackend raise,
    so the caller sees a clear error and can set SCORE_QWEN_DEVICE explicitly.
    """
    try:
        import torch

        if torch.cuda.is_available() and preferred.startswith("cuda"):
            idx = int(preferred.split(":")[1]) if ":" in preferred else 0
            n = torch.cuda.device_count()
            if idx >= n:
                raise RuntimeError(
                    f"{preferred} is not visible ({n} GPU(s)); expose both GPUs "
                    "(CUDA_VISIBLE_DEVICES=0,1) or set SCORE_QWEN_DEVICE to a "
                    "visible card with ~60GB free"
                )
    except RuntimeError:
        raise
    except Exception:  # noqa: BLE001
        pass
    return preferred


def _get_qwen_backend(model_path: str, device: str, max_new_tokens: int,
                      image_max_edge: int):
    key = (model_path, device, max_new_tokens, image_max_edge)
    with _QWEN_INIT_LOCK:
        backend = _QWEN_BACKENDS.get(key)
        if backend is None:
            backends = _import_badcase()
            backend = backends.QwenBackend(
                model_path=model_path,
                device=device,
                max_new_tokens=max_new_tokens,
                image_max_edge=image_max_edge,
                thinking="off",
            )
            _QWEN_BACKENDS[key] = backend
    return backend


def _case_ref_images(case: dict) -> list[str]:
    """Reference image paths from a cases.json entry / T1 JSON."""
    refs: list[str] = []
    for r in case.get("reference_images") or []:
        raw = r.get("local_path") if isinstance(r, dict) else r
        if not raw:
            continue
        p = _resolve_path(raw)
        if _valid_image(p):
            refs.append(str(p))
    if not refs:
        cid = str(case.get("carousel_id") or "")
        fallback = IMAGE_GEN_BASE / "images" / cid / "carousel_0.jpg"
        if _valid_image(fallback):
            refs.append(str(fallback))
    # 2-3 张足够；太多参考图会挤占 27B 的视觉 token。
    return refs[:3]


def _case_candidate_prompts(case: dict, keys: list[str]) -> dict[str, str]:
    imgs = case.get("imgs")
    if not isinstance(imgs, dict):
        return {}
    out: dict[str, str] = {}
    for k in keys:
        e = imgs.get(k)
        if isinstance(e, dict) and e.get("prompt"):
            out[k] = str(e["prompt"])
    return out


def score_badcase(
    case: dict,
    image_paths: list[str],
    *,
    judge: str = "qwen27b",
    backend: Any | None = None,
    model_path: str | None = None,
    device: str | None = None,
    max_new_tokens: int = DEFAULT_QWEN_MAX_NEW_TOKENS,
    image_max_edge: int | None = None,
) -> dict:
    """逐图 badcase 打分。

    Returns (contract fields):
      {"score": float|null, "codes": [...], "per_image": {"img1": [...], ...},
       "reason": str, ["error": str]}
    """
    paths = [str(_resolve_path(p)) for p in image_paths]
    keys = [f"img{i}" for i in range(1, len(paths) + 1)]
    empty_per = {k: [] for k in keys}

    if judge in (None, "", "none", "off"):
        return {
            "score": None,
            "codes": [],
            "per_image": empty_per,
            "reason": "",
            "error": "badcase judge disabled",
        }
    if judge not in {"qwen27b", "qwen", "qwen3.8-27b", "qwen3_8"}:
        return {
            "score": None,
            "codes": [],
            "per_image": empty_per,
            "reason": "",
            "error": f"unknown judge: {judge!r} (use qwen27b / none)",
        }
    if not paths:
        return {
            "score": None,
            "codes": [],
            "per_image": empty_per,
            "reason": "",
            "error": "no candidate images",
        }
    bad = [p for p in paths if not _valid_image(p)]
    if bad:
        return {
            "score": None,
            "codes": [],
            "per_image": empty_per,
            "reason": "",
            "error": f"invalid candidate image(s): {bad}",
        }

    sample = {
        "product": case.get("product") or {},
        "meta": {
            "title": case.get("title"),
            "query": case.get("query"),
            "overlay_text": case.get("overlay_text"),
            "ref_quality": case.get("ref_quality"),
        },
        "ref_images": _case_ref_images(case),
        "candidate_images": paths,
        "candidate_keys": keys,
        "candidate_prompts": _case_candidate_prompts(case, keys),
    }

    try:
        if backend is not None:
            parsed = backend.evaluate_per_image(sample)
        else:
            mdl = model_path or os.environ.get("QWEN27B_MODEL", DEFAULT_QWEN27B_MODEL)
            if not Path(mdl).is_dir():
                # 共享盘单流 ~3.5MB/s，54GB 权重会加载数小时；宁可立即报错。
                return {
                    "score": None,
                    "codes": [],
                    "per_image": empty_per,
                    "reason": "",
                    "error": f"27B model dir not found: {mdl} "
                             "(expected node-local staging; override with QWEN27B_MODEL)",
                }
            dev = _qwen_device(device or os.environ.get("SCORE_QWEN_DEVICE", "cuda:1"))
            # 一次传 2-3 张参考图 + 1-3 张候选图；1280 在 80G 卡上容易 OOM。
            edge = int(image_max_edge or os.environ.get("SCORE_QWEN_IMAGE_EDGE", "1024"))
            qwen = _get_qwen_backend(mdl, dev, int(max_new_tokens), edge)
            with _QWEN_INFER_LOCK:  # 一张卡上只跑一个 27B 请求
                parsed = qwen.evaluate_per_image(sample)
    except Exception as e:  # noqa: BLE001
        return {
            "score": None,
            "codes": [],
            "per_image": empty_per,
            "reason": "",
            "error": f"{type(e).__name__}: {e}",
        }

    per_image = parsed.get("per_image") or {}
    per_image = {k: per_image.get(k, []) for k in keys}
    codes = sorted({d["type"] for defects in per_image.values() for d in defects}
                   | set(parsed.get("codes") or []))
    return {
        "score": parsed.get("score"),
        "codes": codes,
        "per_image": per_image,
        "reason": parsed.get("reason") or "",
    }


# ---------------------------------------------------------------------------
# CLIP 工具（ctr / relevance 共用）
# ---------------------------------------------------------------------------

_CLIP_INIT_LOCK = threading.Lock()
# CPU/单卡上把 CLIP 前向串行化：batch --workers>1 时不同 case 不互相抢线程/显存。
_CLIP_INFER_LOCK = threading.Lock()
_CLIP_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}


def _clip_device(preferred: str | None = None) -> str:
    return preferred or os.environ.get("SCORE_CLIP_DEVICE", "cpu")


def _clip_feature_tensor(out: Any):
    """把 CLIP get_image_features/get_text_features 的输出统一成投影向量。

    transformers < 5 直接返回投影后的 tensor；transformers >= 5（本环境 5.3.0）
    改为返回 BaseModelOutputWithPooling，其中 ``pooler_output`` 已经被替换成
    ``visual_projection(pooler_output)`` / ``text_projection(pooler_output)``，
    与旧版返回值是同一个张量。训练缓存（`tmp/cache/data/vision_emb_l14.npz`
    由 `ctr/prepare_data.py::encode_vision_gpu` 生成）用的正是旧版
    ``get_image_features`` 的输出，因此推理必须取 ``pooler_output``，
    不能取 ``last_hidden_state``（那是逐 token 的未投影序列）。
    """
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


def _get_clip(model_name: str, device: str):
    key = (model_name, device)
    with _CLIP_INIT_LOCK:
        if key not in _CLIP_CACHE:
            import torch
            from transformers import CLIPModel, CLIPProcessor

            if device == "cpu":
                # 小 batch 在 256 核上开 256 个 intra-op 线程反而更慢。
                torch.set_num_threads(min(16, os.cpu_count() or 8))
            model = CLIPModel.from_pretrained(model_name, local_files_only=True)
            processor = CLIPProcessor.from_pretrained(model_name, local_files_only=True)
            model.eval()
            if device != "cpu":
                # 训练时的 vision_emb_l14.npz 是 GPU fp16 编码的；推理也走
                # fp16，特征分布才和 ckpt 训练时一致（CPU 不支持 fp16 conv）。
                model = model.to(device).half()
            _CLIP_CACHE[key] = (model, processor)
        return _CLIP_CACHE[key]


def _clip_image_features(clip_model, processor, device: str, paths: list[str]):
    import torch
    import torch.nn.functional as F

    imgs = _load_rgb_images(paths)
    inputs = processor(images=imgs, return_tensors="pt")
    dtype = next(clip_model.parameters()).dtype
    inputs = {
        k: (v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device))
        for k, v in inputs.items()
    }
    with torch.no_grad():
        feats = _clip_feature_tensor(clip_model.get_image_features(**inputs))
    return F.normalize(feats.float(), dim=-1).cpu().numpy()


def _clip_text_features(clip_model, processor, device: str, texts: list[str]):
    import torch
    import torch.nn.functional as F

    inputs = processor(text=texts, return_tensors="pt", padding=True,
                       truncation=True, max_length=64)
    dtype = next(clip_model.parameters()).dtype
    inputs = {
        k: (v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device))
        for k, v in inputs.items()
    }
    with torch.no_grad():
        feats = _clip_feature_tensor(clip_model.get_text_features(**inputs))
    return F.normalize(feats.float(), dim=-1).cpu().numpy()


def _infer_model_dims(state: dict) -> tuple[int, int]:
    """Infer (vision_dim, text_dim) from a CTR checkpoint's state dict."""
    for key in ("vision_enc.pool.proj.weight", "vision_enc.first_proj.weight"):
        if key in state:
            return int(state[key].shape[1]), int(state["title_proj.weight"].shape[1])
    for key in ("cross.kv.weight", "cross.q_title.weight"):
        if key in state:
            return int(state[key].shape[1]), int(state["title_proj.weight"].shape[1])
    return 512, 512


def _infer_ctr_arch(state: dict) -> dict:
    """Rebuild the CTRRewardModel constructor kwargs from checkpoint keys."""
    vision_arch = "pool"
    if any(k.startswith("vision_enc.encoder.") for k in state):
        vision_arch = "transformer"
    elif any(k.startswith("vision_enc.first_proj.") for k in state):
        vision_arch = "pool_pos"
    fusion = "crossattn" if any(k.startswith("cross.") for k in state) else "concat"
    adapter = any(k.startswith("adapter.") for k in state)
    ocr_in = int(state["ocr_enc.pool.proj.weight"].shape[1]) if "ocr_enc.pool.proj.weight" in state else 780
    ocr_arch = "transformer" if any(k.startswith("ocr_enc.encoder.") for k in state) else (
        "pool_pos" if any(k.startswith("ocr_enc.first_proj.") for k in state) else "pool")
    return {
        "vision_arch": vision_arch,
        "fusion": fusion,
        "adapter": adapter,
        "use_ocr": any(k.startswith("ocr_enc.") for k in state),
        "ocr_in_dim": ocr_in,
        "ocr_arch": ocr_arch,
    }


# ---------------------------------------------------------------------------
# CTR：within-ad 相对分
# ---------------------------------------------------------------------------

_CTR_INIT_LOCK = threading.Lock()
_CTR_CACHE: dict[tuple[str, str, str], dict] = {}

_CTR_FIELDS = {
    "l1_vertical_tag": ("l1_vertical_tag", "l1"),
    "l2_vertical_tag": ("l2_vertical_tag", "l2"),
    "l3_vertical_tag": ("l3_vertical_tag", "l3"),
    "l4_vertical_tag": ("l4_vertical_tag", "l4"),
    "country": ("country", "deliver_country_code"),
    "adgroup_text_language": ("adgroup_text_language", "language"),
    "adgroup_optimize_goal": ("adgroup_optimize_goal", "optimize_goal"),
    "inventory_type": ("inventory_type",),
    "ad_type": ("ad_type",),
    "is_smb_advertiser": ("is_smb_advertiser", "is_smb"),
}


def _load_ctr_state(ckpt: Path, device: str, clip_name: str) -> dict:
    key = (str(ckpt), device, clip_name)
    with _CTR_INIT_LOCK:
        if key in _CTR_CACHE:
            return _CTR_CACHE[key]

        import torch
        from model import CTRRewardModel  # ctr dir is on sys.path

        ck = _torch_load(ckpt)
        state = ck["model"]
        vision_dim, text_dim = _infer_model_dims(state)
        arch = _infer_ctr_arch(state)
        model = CTRRewardModel(
            struct_dim=int(ck["struct_dim"]),
            vision_dim=vision_dim,
            text_dim=text_dim,
            vision_arch=arch["vision_arch"],
            fusion=arch["fusion"],
            adapter=arch["adapter"],
            use_ocr=arch["use_ocr"],
            ocr_in_dim=arch["ocr_in_dim"],
            ocr_arch=arch["ocr_arch"],
        )
        model.load_state_dict(state)
        model.eval()
        if device != "cpu":
            model = model.to(device)
        clip_model, processor = _get_clip(clip_name, device)
        state_obj = {
            "model": model,
            "vocab": ck.get("vocab") or {},
            "clip": clip_model,
            "processor": processor,
            "device": device,
            "lock": threading.Lock(),
        }
        _CTR_CACHE[key] = state_obj
        return state_obj


def _ctr_attrs(case: dict, n_img: int) -> dict:
    attrs: dict[str, Any] = {}
    for name, candidates in _CTR_FIELDS.items():
        val = None
        for c in candidates:
            if case.get(c) not in (None, ""):
                val = case[c]
                break
        attrs[name] = val if val is not None else "__MISSING__"
    try:
        attrs["age"] = max(0, int(case.get("age") or 0))
    except (TypeError, ValueError):
        attrs["age"] = 0
    attrs["n_img"] = n_img
    return attrs


CTR_BACKENDS = ("big2", "v3")


def ctr_backend() -> str:
    """SCORE_CTR_BACKEND: unset / "" / "big2" / "default" -> big2_v1_pool (default); "v3" -> ctr_v3.
    Any other value raises ValueError (a typo must not silently fall back to big2)."""
    raw = os.environ.get("SCORE_CTR_BACKEND", "").strip().lower()
    if raw in ("", "big2", "default"):
        return "big2"
    if raw == "v3":
        return "v3"
    raise ValueError(f"unknown SCORE_CTR_BACKEND={raw!r} (allowed: unset, big2, v3)")


def _score_v3_module():
    v3_dir = str(REWARD_DIR / "ctr_v3")
    if v3_dir not in sys.path:
        sys.path.insert(0, v3_dir)
    import score_v3  # noqa: PLC0415

    return score_v3


class CtrNotReady(RuntimeError):
    pass


def ctr_readiness_probe(device: str | None = None, *, raise_on_error: bool | None = None) -> dict:
    """Startup check that the configured CTR scorer (big2 or v3, incl. bundle + OCR) can score an image.

    Scores two synthetic 256x256 noise PNGs (noise keeps them > 1 KB for _valid_image). Returns a status dict;
    raises CtrNotReady when the scorer is not usable unless raise_on_error=False / IMG_CTR_PROBE_ON_ERROR=warn.
    IMG_CTR_PROBE=0 skips it.
    """
    import random
    import tempfile
    import time as _time

    if os.environ.get("IMG_CTR_PROBE", "1") == "0":
        return {"ctr_probe": "disabled"}
    if raise_on_error is None:
        raise_on_error = os.environ.get("IMG_CTR_PROBE_ON_ERROR", "fail") != "warn"
    t0 = _time.time()
    err, res, backend = None, None, None
    try:
        backend = ctr_backend()
        from PIL import Image

        rng = random.Random(20261202)
        with tempfile.TemporaryDirectory(prefix="ctr_probe_") as td:
            paths = []
            for i in range(2):
                p = os.path.join(td, f"probe{i}.png")
                Image.frombytes("RGB", (256, 256), bytes(rng.getrandbits(8) for _ in range(256 * 256 * 3))).save(p)
                paths.append(p)
            res = score_ctr({"carousel_id": "__ctr_probe__", "title": "probe", "query": ""}, paths, device=device)
        if not isinstance(res, dict) or res.get("score") is None:
            err = (res or {}).get("error") if isinstance(res, dict) else f"bad result {res!r}"
        else:
            import math as _math

            if not _math.isfinite(float(res["score"])):
                err = f"non-finite score {res['score']}"
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
    st = {"ctr_backend": backend, "ctr_probe_ok": int(err is None), "ctr_probe_error": err,
          "ctr_probe_score": None if not isinstance(res, dict) else res.get("score"),
          "ctr_model": None if not isinstance(res, dict) else res.get("model", "big2_v1_pool" if backend == "big2" else None),
          "ctr_probe_seconds": round(_time.time() - t0, 2)}
    if backend == "v3" and err is None:
        st["ctr_v3_bundle"] = os.environ.get("SCORE_CTR_V3_BUNDLE")
    print(f"[ctr] readiness probe: {st}", flush=True)
    if err is not None and raise_on_error:
        raise CtrNotReady(f"CTR scorer not ready ({backend}): {err}")
    return st


def score_ctr(
    case: dict,
    image_paths: list[str],
    *,
    ckpt: str | Path | None = None,
    device: str | None = None,
    clip_name: str | None = None,
) -> dict:
    """同广告内的 CTR reward 相对分（不是 pCTR，不能跨广告比较）。"""
    # 可选后端（默认不变）：SCORE_CTR_BACKEND=v3 -> code/reward/ctr_v3/score_v3.py（去文字偏置的 CTR RM v3）
    try:
        backend = ctr_backend()
    except ValueError as e:   # unknown value: never fall back silently to big2
        return {"score": None, "note": "同广告内相对分", "error": str(e)}
    if backend == "v3":
        return _score_v3_module().score_ctr(case, image_paths, device=device, clip_name=clip_name)
    ckpt = Path(ckpt) if ckpt else _env_path("SCORE_CTR_CKPT", DEFAULT_CTR_CKPT)
    device = _clip_device(device)
    clip_name = clip_name or os.environ.get("SCORE_CLIP_MODEL", DEFAULT_CTR_CLIP)
    note = "同广告内相对分"

    if not ckpt.is_file():
        return {"score": None, "note": note, "error": f"ctr ckpt not found: {ckpt}"}
    paths = [str(_resolve_path(p)) for p in image_paths][:MAX_IMAGES]
    if not paths:
        return {"score": None, "note": note, "error": "no candidate images"}
    bad = [p for p in paths if not _valid_image(p)]
    if bad:
        return {"score": None, "note": note, "error": f"invalid image(s): {bad}"}

    try:
        ctr_infer = _import_ctr()
        st = _load_ctr_state(ckpt, device, clip_name)
        model = st["model"]
        with _CLIP_INFER_LOCK, st["lock"]:
            img_feats = _clip_image_features(st["clip"], st["processor"], device, paths)

            product = case.get("product") or {}
            title = str(case.get("title") or product.get("name") or "").strip()
            query = str(case.get("query") or "").strip()
            txt_feats = _clip_text_features(
                st["clip"], st["processor"], device,
                [title or FEED_QUERY_TOKEN, query or FEED_QUERY_TOKEN],
            )
            attrs = _ctr_attrs(case, len(paths))
            struct = ctr_infer._struct_vec(st["vocab"], attrs)

            import numpy as np
            import torch

            n = len(img_feats)
            vis = np.zeros((MAX_IMAGES, img_feats.shape[1]), dtype=np.float32)
            vis[:n] = img_feats
            mask = np.zeros(MAX_IMAGES, dtype=bool)
            mask[:n] = True
            with torch.no_grad():
                s = model.score(
                    torch.from_numpy(vis[None]).to(device),
                    torch.from_numpy(mask[None]).to(device),
                    torch.from_numpy(txt_feats[0][None]).to(device),
                    torch.from_numpy(txt_feats[1][None]).to(device),
                    torch.from_numpy(struct[None]).to(device),
                )
        return {"score": round(float(s[0]), 4), "note": note}
    except Exception as e:  # noqa: BLE001
        return {"score": None, "note": note, "error": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------------------
# Relevance：CLIP-L/14 LoRA，query × 图集
# ---------------------------------------------------------------------------

_REL_INIT_LOCK = threading.Lock()
_REL_CACHE: dict[tuple[str, str], dict] = {}

# LoRA 加载需要 peft，但 unifiedreward 这个共享 venv 里没有装（也不应该改它）。
# 用现成的 wheel 目录：优先节点本地 staging（NVMe 快），回退仓库 tmp/pylibs。
_PEFT_LIB_CANDIDATES = (
    Path("/mnt/local/localcache00/pylibs_peft"),
    REPO_ROOT / "tmp/pylibs/peft_py311",
)
_PEFT_READY = False


def _ensure_peft_libs() -> None:
    """让 `import peft` 可用，不修改共享 venv。幂等，可多次调用。"""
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
                # append 而不是 insert：venv 里已有的新版依赖（numpy/safetensors/
                # transformers…）优先，只补缺的 peft/accelerate。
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
        d = str(REWARD_DIR / "relevance")
        if d not in sys.path:
            sys.path.insert(0, d)
        import train_clip_finetune as rt

        ck = _torch_load(ckpt)
        args = ck.get("args") or {}
        clip_name = ck.get("clip_name") or DEFAULT_RELEVANCE_CLIP
        fusion_mode = ck.get("fusion_mode", "max")
        if fusion_mode != "max":
            raise RuntimeError(
                f"relevance fusion={fusion_mode!r} is not supported by score_carousel "
                "(only max-cos; pick a fusion=max ckpt)"
            )
        # 串行化 CLIP 权重加载：两个 worker 同时从 NAS 拉 L/14 会互相拖慢。
        with _CLIP_INIT_LOCK:
            if device == "cpu":
                import torch

                torch.set_num_threads(min(16, os.cpu_count() or 8))
            model, processor, fusion = rt.build_model(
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
        _missing, unexpected = model.load_state_dict(ck["model"], strict=False)  # LoRA 只存 adapter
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
    """query × 图集相关性：{"score": 0-1, "label": 高相关|中相关|低相关}。

    label 用 relevance 模型自带的 4 档阈值；「不相关」按契约并入「低相关」。
    """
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
        # query 缺失时退回标题/商品名，保证页面仍有分数；口径见 README。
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
            label = "低相关"  # 含模型 4 档里的「不相关」
        score = float(torch.sigmoid(torch.tensor(max_cos / st["tau"])))
        return {"score": round(score, 4), "label": label}
    except Exception as e:  # noqa: BLE001
        return {"score": None, "label": None, "error": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------------------
# 对外入口
# ---------------------------------------------------------------------------


def score_case(
    case: dict,
    image_paths: list[str],
    *,
    judge: str = "qwen27b",
    badcase_backend: Any | None = None,
) -> dict:
    """三路 reward 一次打完。

    case       : cases.json 的一条（含 carousel_id/query/product/reference_images）
    image_paths: 按 img1,img2,... 顺序的生成图绝对路径
    judge      : qwen27b（默认）；"none" 跳过 badcase
    badcase_backend: 仅测试用，注入一个带 evaluate_per_image(sample) 的对象

    返回字段严格按 agent_baseline_CONTRACT.md：
      {"ctr": {"score","note"}, "relevance": {"score","label"},
       "badcase": {"score","codes","per_image","reason"}}
    失败的一路返回 score=null + error，绝不静默给 0 分。
    """
    if not isinstance(case, dict):
        raise TypeError("case must be a dict")
    paths = [str(p) for p in image_paths]
    if not paths:
        raise ValueError("image_paths is empty")

    bad = score_badcase(case, paths, judge=judge, backend=badcase_backend)
    ctr = score_ctr(case, paths)
    rel = score_relevance(case, paths)

    def _pick(d: dict, fields: tuple[str, ...]) -> dict:
        out = {k: d[k] for k in fields if k in d}
        if d.get("error"):
            out["error"] = d["error"]
        return out

    return {
        "ctr": _pick(ctr, ("score", "note")),
        "relevance": _pick(rel, ("score", "label")),
        "badcase": _pick(bad, ("score", "codes", "per_image", "reason")),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_CASES_INDEX_CACHE: dict[str, dict[str, dict]] = {}


def _cases_index(path: str | Path) -> dict[str, dict]:
    path = str(Path(path).resolve())
    if path in _CASES_INDEX_CACHE:
        return _CASES_INDEX_CACHE[path]
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    idx: dict[str, dict] = {}
    if isinstance(data, dict):
        for url, c in data.items():
            if not isinstance(c, dict):
                continue
            cid = str(c.get("carousel_id") or "")
            if cid:
                idx[cid] = c
    _CASES_INDEX_CACHE[path] = idx
    return idx


def _resolve_case(case_obj: dict, cases_json: str | Path) -> dict:
    """T1 的 <cid>.json 只存生成结果；补上 cases.json 里的 product/参考图。"""
    if case_obj.get("product") or case_obj.get("reference_images"):
        return case_obj
    cid = str(case_obj.get("carousel_id") or "")
    try:
        orig = _cases_index(cases_json).get(cid)
    except Exception:  # noqa: BLE001
        orig = None
    if orig is None:
        return case_obj
    merged = dict(orig)
    for k in ("query", "title", "plan", "imgs", "gen_model", "run"):
        if case_obj.get(k) not in (None, "", {}, []):
            merged[k] = case_obj[k]
    merged["carousel_id"] = cid or orig.get("carousel_id")
    return merged


def _images_from_obj(obj: dict) -> list[str]:
    imgs = obj.get("imgs")
    entries: list[tuple[str, dict]] = []
    if isinstance(imgs, dict):
        entries = sorted(
            ((str(k), v) for k, v in imgs.items() if isinstance(v, dict)),
            key=lambda kv: _natural_key(kv[0]),
        )
    elif isinstance(imgs, list):
        entries = [(f"img{i}", v) for i, v in enumerate(imgs, 1) if isinstance(v, dict)]
    out: list[str] = []
    for _, e in entries:
        if e.get("ok") is False and not e.get("image"):
            continue
        raw = e.get("image") or e.get("path")
        if not raw:
            continue
        p = _resolve_path(raw)
        if _valid_image(p):
            out.append(str(p))
    return out


def _images_from_dir(directory: str | Path) -> list[str]:
    d = Path(directory)
    if not d.is_dir():
        return []
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    files = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in exts]
    # 优先 img1/img2...；没有编号前缀时按自然序取全部图。
    numbered = [p for p in files if re.search(r"img[_\-\s]*\d+", p.stem, re.I)]
    chosen = numbered or files
    return [str(p) for p in sorted(chosen, key=_natural_key)]


def _images_for_run_case(data: dict, json_path: Path) -> list[str]:
    out = _images_from_obj(data)
    if out:
        return out
    cid = str(data.get("carousel_id") or json_path.stem)
    return _images_from_dir(json_path.parent / cid)


def _run_one_json(json_path: Path, cases_json: str | Path, judge: str) -> tuple[str, dict | None, str | None]:
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    case = _resolve_case(data, cases_json)
    images = _images_for_run_case(data, json_path)
    if not images:
        # 把失败原因写进 JSON，页面/后续 agent 能看到，而不是静默 0 分。
        rewards = {
            "ctr": {"score": None, "note": "同广告内相对分",
                    "error": "no valid images"},
            "relevance": {"score": None, "label": None,
                          "error": "no valid images"},
            "badcase": {"score": None, "codes": [], "per_image": {},
                        "reason": "", "error": "no valid images"},
        }
        data["rewards"] = rewards
        _atomic_write_json(json_path, data)
        return "error", rewards, "no valid images"
    rewards = score_case(case, images, judge=judge)
    data["rewards"] = rewards
    _atomic_write_json(json_path, data)
    return "ok", rewards, None


def _print_rewards_line(name: str, rewards: dict | None, err: str | None) -> None:
    if err:
        print(f"[score] {name}: ERROR {err}", flush=True)
        return
    assert rewards is not None
    ctr = rewards.get("ctr", {})
    rel = rewards.get("relevance", {})
    bad = rewards.get("badcase", {})
    per = bad.get("per_image") or {}
    n_def = sum(len(v) for v in per.values())
    print(
        f"[score] {name}: ctr={ctr.get('score')} rel={rel.get('score')}"
        f"/{rel.get('label')} badcase={bad.get('score')} "
        f"codes={bad.get('codes')} per_image_defects={n_def}"
        + ("".join(f" | {k}:{v.get('score') or v.get('error')}" for k, v in
                   (("ctr", ctr), ("rel", rel), ("bad", bad)) if v.get("error"))),
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="三路 reward 统一打分入口")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--case-json", help="单条：T1 的 <cid>.json 或 cases.json 的一条")
    src.add_argument("--run-dir", help="批量：agent_baseline/<run> 目录")
    ap.add_argument("--images", help="单条：图片目录（img1.png/img2.png...）")
    ap.add_argument("--cases-json", default=str(DEFAULT_CASES_JSON),
                    help="原始 cases.json（T1 json 缺 product/参考图时用于补齐）")
    ap.add_argument("--judge", default="qwen27b",
                    help="badcase judge：qwen27b（默认）/ none")
    ap.add_argument("--workers", type=int, default=1, help="批量并发数（27B 仍串行占一张卡）")
    ap.add_argument("--limit", type=int, default=0, help="批量最多处理 N 个 case")
    ap.add_argument("--force", action="store_true", help="已有 rewards 也重打")
    ap.add_argument("--out-json", help="单条结果另存路径")
    args = ap.parse_args(argv)

    if args.case_json:
        with open(args.case_json, encoding="utf-8") as f:
            data = json.load(f)
        case = _resolve_case(data, args.cases_json)
        images = _images_from_dir(args.images) if args.images else _images_from_obj(data)
        if not images:
            print(f"[score] no valid images for {args.case_json}", file=sys.stderr)
            return 2
        rewards = score_case(case, images, judge=args.judge)
        _print_rewards_line(Path(args.case_json).stem, rewards, None)
        out = json.dumps(rewards, ensure_ascii=False, indent=2)
        print(out, flush=True)
        if args.out_json:
            _atomic_write_json(args.out_json, rewards)
        return 0

    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        print(f"[score] run dir not found: {run_dir}", file=sys.stderr)
        return 2
    files = sorted(run_dir.glob("*.json"), key=lambda p: _natural_key(p.stem))

    todo: list[Path] = []
    skipped = 0
    for p in files:
        try:
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:  # noqa: BLE001
            print(f"[score] skip unreadable {p}: {e}", file=sys.stderr)
            continue
        if data.get("rewards") and not args.force:
            skipped += 1
            continue
        todo.append(p)
    if args.limit:
        todo = todo[: args.limit]

    print(f"[score] run={run_dir} total={len(files)} todo={len(todo)} "
          f"skipped={skipped} workers={args.workers} judge={args.judge}", flush=True)

    ok = err = 0

    def work(p: Path):
        try:
            return p, *_run_one_json(p, args.cases_json, args.judge)
        except Exception as e:  # noqa: BLE001
            return p, "error", None, f"{type(e).__name__}: {e}"

    if args.workers <= 1:
        for p in todo:
            _, status, rewards, error = work(p)
            _print_rewards_line(p.stem, rewards, error)
            ok += status == "ok"
            err += status != "ok"
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(work, p) for p in todo]
            for fut in as_completed(futs):
                p, status, rewards, error = fut.result()
                _print_rewards_line(p.stem, rewards, error)
                ok += status == "ok"
                err += status != "ok"

    print(f"[score] done ok={ok} skipped={skipped} error={err} run={run_dir}", flush=True)
    return 0 if err == 0 else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        raise SystemExit(1)
