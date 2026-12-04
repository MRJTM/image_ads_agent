#!/usr/bin/env python3
"""plan 文本侧 encoder 抽象（E0–E6），供 prepare_plan_feats_multi.py / cmp 脚本复用。

统一接口：

    enc = build_encoder("E0", threads=16)
    emb = enc.encode(["some text", "另一段中文"])   # (N, D) float32，已 L2 归一化
    enc.dim, enc.max_len, enc.spec

各 encoder 的取特征方式：
  clip   : CLIPModel.get_text_features（投影后的文本向量），padding=True
  siglip : SiglipModel.get_text_features，padding="max_length"（与原 prepare_plan_feats 一致）
  xlmr   : XLM-R/BGE-m3 的 [CLS] 隐状态（sentence-transformers 的 CLS pooling）
  qwen3  : Qwen3-Embedding 的 last-token 隐状态；tokenizer 用 left padding，
           取 hidden[:, -1] 才是真实的最后一个 token（官方用法）

设计约束：每个 encoder 对单条文本独立编码，所以同一段文本在任何上下文里得到同一向量，
「分段编码」和「整段编码」只是切片方式不同，可以互相复用。
"""
from __future__ import annotations

import os

import numpy as np

CKPT = os.environ.get("PLAN_RM_CKPT", "/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/models")

# id -> 规格。dim 只做期望值校验，真实维度以模型输出为准。
REGISTRY = {
    "E0": {"kind": "clip", "path": os.path.join(CKPT, "openai/clip-vit-base-patch32"),
           "max_len": 64, "dim": 512, "label": "CLIP-B/32 文本塔（现状基线）"},
    "E1": {"kind": "clip", "path": os.path.join(CKPT, "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"),
           "max_len": 77, "dim": 1024, "label": "CLIP-ViT-H/14-laion2B 文本塔"},
    "E2": {"kind": "siglip", "path": os.path.join(CKPT, "google/siglip-so400m-patch14-384"),
           "max_len": 64, "dim": 1152, "label": "SigLIP-so400m 文本塔"},
    "E3": {"kind": "xlmr", "path": os.path.join(CKPT, "BAAI/bge-m3"),
           "max_len": 512, "dim": 1024, "label": "BGE-M3 dense（CLS，多语言长文本）"},
    "E4": {"kind": "qwen3", "path": os.path.join(CKPT, "Qwen/Qwen3-Embedding-0.6B"),
           "max_len": 512, "dim": 1024, "label": "Qwen3-Embedding-0.6B（last-token）"},
    "E5": {"kind": "qwen3", "path": os.path.join(CKPT, "Qwen/Qwen3-Embedding-4B"),
           "max_len": 512, "dim": 2560, "label": "Qwen3-Embedding-4B（last-token）"},
    # E6 只是「整段编码」的切片方式，模型复用 --base-encoder（默认 E4）
    "E6": {"kind": "qwen3", "path": None, "max_len": 512, "dim": 1024,
           "label": "整段编码（E6 = 较好的 E3/E4 之一，N=1）"},
    # 可选
    "E7": {"kind": "qwen3", "path": os.path.join(CKPT, "Qwen/Qwen3-Embedding-8B"),
           "max_len": 512, "dim": 4096, "label": "Qwen3-Embedding-8B（可选）"},
    "E8": {"kind": "qwen3vl", "path": os.path.join(CKPT, "Qwen/Qwen3-VL-Embedding-2B"),
           "max_len": 512, "dim": 2048, "label": "Qwen3-VL-Embedding-2B（文本模式，可选）"},
}


def _raw_sd(path: str, want=None):
    """读出 state_dict；want 给定时只加载需要的 key（safetensors 懒加载 / bin mmap）。"""
    import glob as _glob
    import torch

    cand = [p for p in sorted(_glob.glob(os.path.join(path, "*.safetensors")))
            if "open_clip" not in os.path.basename(p)]
    if cand:
        from safetensors import safe_open
        fh = safe_open(cand[0], framework="pt")
        ks = fh.keys() if want is None else [k for k in fh.keys() if k in want]
        return {k: fh.get_tensor(k) for k in ks}
    sd = torch.load(os.path.join(path, "pytorch_model.bin"), map_location="cpu",
                    mmap=True, weights_only=True)
    ks = list(sd.keys()) if want is None else [k for k in sd.keys() if k in want]
    return {k: sd[k] for k in ks}


def _load_text_tower(path: str, kind: str):
    """只加载文本塔（丢掉视觉塔）：CLIP-H 全量 3.9GB → 文本塔 1.4GB。

    本机 cgroup 只有 16GB，全量模型会 OOM，故 clip/siglip 都走这条路。
    返回 (text_model, text_projection or None)。
    """
    from transformers import AutoConfig, CLIPTextModel, SiglipTextModel

    cfg = AutoConfig.from_pretrained(path)
    tcfg = cfg.text_config
    model = CLIPTextModel(tcfg) if kind == "clip" else SiglipTextModel(tcfg)
    want = model.state_dict()
    # 不同 transformers 版本对「独立文本塔」的 key 带不带 text_model. 前缀不一致，按模型自身 key 取
    cand_keys = set(want) | {"text_model." + k for k in want} | {"text_projection.weight"}
    raw = _raw_sd(path, cand_keys)
    sd = {k: raw[k] for k in want if k in raw}
    if not sd:
        sd = {k: raw["text_model." + k] for k in want if ("text_model." + k) in raw}
    msg = model.load_state_dict(sd, strict=False)
    if msg.missing_keys:
        # position_ids 等 buffer 由构造时生成，允许缺失；真有 weight 缺失就报错
        bad = [k for k in msg.missing_keys if "position_ids" not in k]
        if bad:
            raise SystemExit(f"文本塔权重缺失 {len(bad)} 项，例如 {bad[:3]}")
    proj = None
    if kind == "clip":
        if "text_projection.weight" not in raw:
            raise SystemExit(f"{path} 里找不到 text_projection.weight")
        proj = raw["text_projection.weight"].clone()
    return model.eval(), proj


class HFTextEncoder:
    """一个冻结的 HF 文本 encoder。CPU 上 fp32 推理，batch 内 padding 到最长。"""

    def __init__(self, spec: dict, dtype: str = "float32", batch_size: int = 64, threads: int | None = None,
                 device: str = "cpu"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        if threads:
            torch.set_num_threads(int(threads))
        self.torch = torch
        self.spec = spec
        self.kind = spec["kind"]
        self.max_len = int(spec["max_len"])
        self.batch_size = int(batch_size)
        self.dtype = getattr(torch, dtype)
        path = spec["path"]
        if not os.path.isdir(path):
            raise SystemExit(f"encoder 权重不存在：{path}")
        self.tok = AutoTokenizer.from_pretrained(path)
        if self.kind in ("qwen3", "qwen3vl"):
            # last-token pooling 必须左填充，否则 hidden[:, -1] 取到的是 pad
            self.tok.padding_side = "left"
        self.text_proj = None
        if self.kind in ("clip", "siglip") and os.environ.get("PLAN_RM_TEXT_ONLY", "1") == "1":
            self.model, self.text_proj = _load_text_tower(path, self.kind)
        else:
            self.model = AutoModel.from_pretrained(path, dtype=self.dtype).eval()
        self.dim = int(getattr(self.model.config, "hidden_size", spec["dim"]))
        if self.text_proj is not None:
            self.dim = int(self.text_proj.shape[0])
        self.device = torch.device(device)
        self.model = self.model.to(self.device)
        if self.text_proj is not None:
            self.text_proj = self.text_proj.to(self.device)

    def _encode_batch(self, texts):
        torch = self.torch
        if self.kind in ("clip", "siglip"):
            kw = dict(return_tensors="pt", padding=True, truncation=True, max_length=self.max_len)
            if self.kind == "siglip":
                kw["padding"] = "max_length"
            inp = self.tok(text=list(texts), **kw).to(self.device)
            with torch.inference_mode():
                feats = self.model(**inp).pooler_output
                if self.text_proj is not None:
                    feats = feats @ self.text_proj.t()
        else:
            inp = self.tok(list(texts), return_tensors="pt", padding=True,
                           truncation=True, max_length=self.max_len).to(self.device)
            with torch.inference_mode():
                hs = self.model(**inp).last_hidden_state
            if self.kind in ("qwen3", "qwen3vl"):
                feats = hs[:, -1]       # left padding → 末位是真 token
            else:
                feats = hs[:, 0]        # xlmr / bge-m3：CLS pooling
        feats = feats.float()
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return feats.cpu().numpy().astype(np.float32)

    def encode(self, texts, token_budget: int = 0):
        """按 token 长度排序后批处理（CPU 上少 padding 可快 2-3 倍），结果按原顺序返回。

        token_budget>0 时按「batch 内最长长度 × 条数 ≤ budget」动态组 batch，
        防止长文本（whole 模式 / max_len=512）在 16G cgroup 里把激活撑爆。
        """
        texts = [str(t) for t in texts]
        n = len(texts)
        out = np.zeros((n, self.dim), dtype=np.float32)
        if n == 0:
            return out
        enc = self.tok(texts, truncation=True, max_length=self.max_len)["input_ids"]
        lens = [len(x) for x in enc]
        order = sorted(range(n), key=lambda i: lens[i])
        batches, cur = [], []
        for i in order:
            if cur and (len(cur) >= self.batch_size or
                        (token_budget and lens[i] * (len(cur) + 1) > token_budget)):
                batches.append(cur)
                cur = []
            cur.append(i)
        if cur:
            batches.append(cur)
        for idx in batches:
            out[idx] = self._encode_batch([texts[i] for i in idx])
        return out


def resolve_spec(encoder_id: str, base_encoder: str | None = None) -> dict:
    eid = encoder_id.upper()
    if eid not in REGISTRY:
        raise SystemExit(f"未知 encoder {encoder_id}，可选 {sorted(REGISTRY)}")
    spec = dict(REGISTRY[eid])
    if spec["path"] is None:                      # E6：复用 base encoder 的模型
        base = (base_encoder or "E4").upper()
        if base not in REGISTRY or REGISTRY[base]["path"] is None:
            raise SystemExit(f"E6 需要合法的 --base-encoder，收到 {base_encoder}")
        spec["path"] = REGISTRY[base]["path"]
        spec["dim"] = REGISTRY[base]["dim"]
        spec["label"] = f"整段编码（backbone={base}）"
    return spec


def build_encoder(encoder_id: str, base_encoder: str | None = None, dtype: str = "float32",
                  batch_size: int = 64, threads: int | None = None, device: str = "cpu") -> HFTextEncoder:
    return HFTextEncoder(resolve_spec(encoder_id, base_encoder), dtype=dtype,
                         batch_size=batch_size, threads=threads, device=device)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="E0")
    ap.add_argument("--base-encoder", default=None)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--texts", nargs="+", default=["a dog wearing a muzzle", "中文本地化广告文案测试"])
    a = ap.parse_args()
    enc = build_encoder(a.encoder, a.base_encoder, threads=a.threads)
    v = enc.encode(a.texts)
    print(f"{a.encoder} dim={v.shape} norms={np.linalg.norm(v, axis=1)}")