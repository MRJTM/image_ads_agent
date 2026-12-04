#!/usr/bin/env python
"""GRPO 训练环境自检（CPU 可跑，不加载 8B 权重）。

用法:
    code/rl/envs/venv_rl/bin/python code/rl/envs/check_env.py [--model-dir DIR]

检查项:
  1. torch / transformers / peft / accelerate 版本与 CUDA 可用性；
  2. AutoConfig 解析 Qwen3-VL 结构（仅 config.json）；
  3. AutoProcessor 加载 processor/tokenizer，喂 2 张本地图片 + 文本，
     打印 input_ids 长度、pixel_values / image_grid_thw 形状；
  4. 断言多图 chat template 生效：<|vision_start|> 数 == 图片数；
  5. 如实报告权重分片是否存在（不做任何加载）。
退出码 0 = 全部通过。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

DEFAULT_HF_HUB = Path("/mnt/bn/genai-global-apply-ml/zhijie/hf_cache/hub")
DEFAULT_MODEL_GLOB = "models--Qwen--Qwen3-VL-8B-Instruct/snapshots/*"
# 本地测试图片（真实文件，读入后缩放到小尺寸，避免 2k 图爆内存）
DEFAULT_IMAGES = [
    "/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/benchmark/restore_input/photo_91e053dc.jpg",
    "/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/benchmark/restore_input/out/v1_qwen_edit_2k.png",
]


def resolve_model_dir(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    env = os.environ.get("QWEN_VL_DIR") or os.environ.get("QWEN3VL_DIR")
    if env:
        return Path(env)
    cands = sorted(glob.glob(str(DEFAULT_HF_HUB / DEFAULT_MODEL_GLOB)))
    if not cands:
        raise SystemExit(f"找不到 Qwen3-VL snapshot: {DEFAULT_HF_HUB / DEFAULT_MODEL_GLOB}")
    return Path(cands[-1])


def check_versions() -> None:
    import accelerate
    import peft
    import torch
    import transformers

    print("=== 1. versions ===")
    print(f"python           {sys.version.split()[0]}  ({sys.executable})")
    print(f"torch            {torch.__version__}   (cuda build {torch.version.cuda})")
    print(f"transformers     {transformers.__version__}")
    print(f"peft             {peft.__version__}")
    print(f"accelerate       {accelerate.__version__}")
    print(f"cuda_available   {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"cuda_device_count {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  gpu[{i}] {torch.cuda.get_device_name(i)}")


def check_config(model_dir: Path):
    from transformers import AutoConfig

    print("\n=== 2. AutoConfig ===")
    cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    print(f"model_type       {cfg.model_type}")
    print(f"architectures    {cfg.architectures}")
    print(f"image_token_id   {getattr(cfg, 'image_token_id', None)}")
    print(f"vision_start_id  {getattr(cfg, 'vision_start_token_id', None)}")
    print(f"hidden_size      {cfg.text_config.hidden_size}")
    print(f"num_hidden_layers {cfg.text_config.num_hidden_layers}")
    print(f"patch_size       {cfg.vision_config.patch_size}, merge {cfg.vision_config.spatial_merge_size}")
    assert cfg.model_type == "qwen3_vl", cfg.model_type
    assert cfg.architectures and "Qwen3VLForConditionalGeneration" in cfg.architectures
    return cfg


def check_weights(model_dir: Path) -> dict:
    print("\n=== 3. weight shards (只检查存在性，不加载) ===")
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.exists():
        print("  !! model.safetensors.index.json 不存在")
        return {"ok": False}
    index = json.loads(index_path.read_text())
    shards = sorted(set(index.get("weight_map", {}).values()))
    total = 0
    for name in shards:
        p = model_dir / name
        size = p.stat().st_size if p.exists() else 0
        total += size
        print(f"  {name:32s} {'OK' if size else 'MISSING':7s} {size / 2**30:8.2f} GiB")
    print(f"  shards={len(shards)}  total={total / 2**30:.1f} GiB")
    return {"ok": all((model_dir / s).exists() for s in shards), "shards": len(shards), "total_gib": total / 2**30}


def check_processor(model_dir: Path, images: list[str], cfg):
    from PIL import Image
    from transformers import AutoProcessor

    print("\n=== 4. AutoProcessor multi-image ===")
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    tok = processor.tokenizer
    print(f"processor_class  {type(processor).__name__}")
    print(f"image_processor  {type(getattr(processor, 'image_processor', None)).__name__}")
    print(f"tokenizer_class  {type(tok).__name__}")

    loaded = []
    for p in images:
        im = Image.open(p).convert("RGB")
        im.thumbnail((448, 448))  # 真实本地图片，缩到小尺寸控制 token 数
        loaded.append(im)
        print(f"  image {p}  orig_size={Image.open(p).size} -> {im.size}")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": images[0]},
                {"type": "image", "image": images[1]},
                {"type": "text", "text": "对比这两张广告图，用一句话说明第二张好在哪里。"},
            ],
        }
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    vision_start = tok.convert_tokens_to_ids("<|vision_start|>")
    image_pad = tok.convert_tokens_to_ids("<|image_pad|>")
    n_vs_text = prompt.count("<|vision_start|>")
    n_pad_text = prompt.count("<|image_pad|>")
    print(f"chat_template    vision_start={n_vs_text}  image_pad_placeholders={n_pad_text}  prompt_chars={len(prompt)}")

    inputs = processor(text=[prompt], images=loaded, return_tensors="pt")
    ids = inputs["input_ids"]
    pv = inputs.get("pixel_values")
    grid = inputs.get("image_grid_thw")
    n_vs_ids = int((ids == vision_start).sum())
    n_pad_ids = int((ids == image_pad).sum())
    print(f"input_ids        {tuple(ids.shape)}")
    print(f"pixel_values     {tuple(pv.shape) if pv is not None else None}  dtype={pv.dtype if pv is not None else None}")
    print(f"image_grid_thw   {grid.tolist() if grid is not None else None}")
    print(f"in input_ids     vision_start={n_vs_ids}  image_pad={n_pad_ids} (=vision patch tokens)")

    n_images = len(loaded)
    assert n_vs_text == n_images, f"chat template vision_start={n_vs_text} != 图片数 {n_images}"
    assert n_vs_ids == n_images, f"input_ids vision_start={n_vs_ids} != 图片数 {n_images}"
    assert n_pad_ids >= n_images, f"image_pad={n_pad_ids} < 图片数 {n_images}"
    assert grid is not None and grid.shape[0] == n_images, "image_grid_thw 行数 != 图片数"
    assert pv is not None and pv.shape[0] > n_images, "pixel_values 行数异常"
    print("ASSERT_OK multi-image processor")
    return {
        "input_ids_shape": list(ids.shape),
        "pixel_values_shape": list(pv.shape),
        "image_grid_thw": grid.tolist(),
        "vision_start": n_vs_ids,
        "image_pad": n_pad_ids,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--image", action="append", default=None, help="可重复，默认 2 张内置本地图")
    args = ap.parse_args()

    model_dir = resolve_model_dir(args.model_dir)
    print(f"model_dir        {model_dir}")
    print(f"exists           {model_dir.is_dir()}")
    if not model_dir.is_dir():
        return 2

    check_versions()
    cfg = check_config(model_dir)
    weights = check_weights(model_dir)
    result = check_processor(model_dir, args.image or DEFAULT_IMAGES, cfg)

    print("\n=== SUMMARY ===")
    print(json.dumps({"model_dir": str(model_dir), "weights": weights, "processor": result}, ensure_ascii=False, indent=2))
    print("CHECK_ENV_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())