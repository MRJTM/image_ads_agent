#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CTR RM v5 主线训练与评测 CLI 入口（spec：shared_context/code_dev/20261208_1715_ctr_v5_model.md §3.4–3.5、§6）。

核心作用：
  提供当前主线 v5 三输入臂（`img` / `plan` / `both`）全生命周期的四个子命令：`prepare`（离线 tokenize 缓存）、
  `struct`（免实例化参数量表）、`train`（多臂 × 多 seed 训练、val `inter_auc` 选优、打分与 `eval_harness_v5` 联动）、
  `score`（从 ckpt 复原校验指纹并重打分）。支持 `--config <yaml>` 配置加载与 CLI 覆写。
  各训练入口对照见 `code/reward/ctr/train/README.md`，模型演进见 `code/reward/ctr/model/README.md`。

输入（默认数据/输出根来自 `dataset_v5.DS.REPO`，即 `code.paths.REPO_ROOT` 下的 `<repo>/tmp/...`）：
  - `labels_v2_units.csv`、`split_v5.py` 产出的冻结 `{train,val,test}_pairs.csv` + `split.json`；
  - carousel 视觉特征 + 反推生成的 plan 文本特征/token 缓存 + 可选 OCR（URL 解析得到的图不进 CTR 输入）；
  - 可选 YAML 配置 `code/reward/ctr/config/ctr_rm_v5_*.yaml`。

输出：
  - run 根目录 `<out>/{settings.json, run.log, done.json, arms_summary.md, arms_summary.json, config_resolved.yaml}`；
  - 每个输入臂 `<out>/<model>/{settings.json, train.log, eval_v5.json, eval_v5_report.md}`；
  - 每个 seed `<out>/<model>/seed<k>/{ckpt.pt, train_log.jsonl, val_log.jsonl, scores_{val,test,train}.npz, metrics.json, done.json}`。

与其他模块的关系：
  - 委托 `data/dataset_v5.py` 装载数据、`model/ctr_rm_v5.py`（懒加载）构造模型、`trainer/ctr_rm_trainer.py` 执行核心训练循环、
    `eval/eval_harness_v5.py` 算四大指标（inter/cross/iso-inter/iso-cross）与 bootstrap CI、`code/tools/train_config.py` 解析 YAML；
  - **指纹机制**：`CODE_FILES` 中 6 个核心文件的 MD5 会写入 `done.json["manifest"]["code_md5"]`，任一文件改动都会使断点续训自动重跑。

子命令：
  prepare   离线 tokenize：plan + OCR 文本 → Qwen3-VL token id 缓存 npz（路径 A / C 用；不需要 torch、不联网）
  struct    打印 / 导出结构与参数量表（三个输入臂 × 文本开关；只读切分、特征头和 token 缓存，不建模型）
  train     训练 + val 选模 + 落 scores + 自动调 eval_harness_v5（见下）
  score     从 ckpt 重新打分（不训练）

train 的做法：
  - 三个输入臂 --inputs img|plan|both（可一次给多个，顺序各训一遍；模型目录名默认 = 臂名[_<text>][_inter][_tag]，
    --name 整体改名）。除 inputs / text 外的超参、步数在同一份切分下逐项相同（settings.json 的 frozen_hp + 其哈希，
    三臂直接对账）。
  - pairwise BCE 只用 is_ctr20=1 的 pair；isq 权重 1/n_campaign^alpha（alpha 默认 0.5；n = 该 campaign 参与的 ctr20 pair 数，
    cross pair 取两侧 campaign 权重的几何平均）；inter:cross 按 1:1 进 batch（--pair-type inter 切成只训 inter）。
  - AdamW(lr 1e-4, wd 0.1) + 5% warmup 的 cosine；batch 128；梯度裁剪 5；steps = 2 epoch × ctr20 pair 数 / batch（--steps 覆盖）。
  - 每 --eval-every(200) 步：train 采样 AUC（inter/cross/overall → train_log.jsonl）与 val AUC
    （inter/cross/overall/iso-inter/iso-cross → val_log.jsonl）；val inter-AUC 严格更优才写 ckpt.pt，并记 best step。
  - 每个 seed 训完用 best ckpt 打分：scores_val.npz / scores_test.npz（unit 行号 → 分数）[+ scores_train.npz] 与 metrics.json；
    全部 seed 结束后对 <model>/seed*/scores_*.npz 调 eval_harness_v5 → <model>/eval_v5.json + eval_v5_report.md，
    4 个 test 指标（含 CI）回写进各 seed 的 metrics.json。
  - 产物：tmp/output/<ts>_ctr_v5/<model>/seed<k>/{ckpt.pt, train_log.jsonl, val_log.jsonl, scores_val.npz,
    scores_test.npz, metrics.json, [scores_train.npz], done.json}；<model>/{settings.json, train.log, eval_v5.*}；
    run 根目录 {settings.json, run.log, done.json, arms_summary.md, arms_summary.json}。
  - 一个臂失败不拖累其余臂（记进根 settings.json 的 arms_failed，最后以非零码退出）；已有 done.json 的 seed 默认跳过。
  - 根 settings.json 的 arms / arms_failed 与 done.json 的 arms、arms_summary 的行，都按模型目录名记：同一个臂的消融
    （--tag / --name / --pair-type / --drop-id-fields）跑进同一份 --out 时各占一项，互不覆盖。

跑法（正式训练在 GPU worker 上跑，devbox 只做 smoke）：
  python3 code/reward/ctr/train/train_ctr_rm_v5.py prepare                      # 一次性：token 缓存
  python3 code/reward/ctr/train/train_ctr_rm_v5.py struct                        # 参数量表
  python3 code/reward/ctr/train/train_ctr_rm_v5.py train --inputs both --device cuda
  python3 code/reward/ctr/train/train_ctr_rm_v5.py train --inputs img plan both  # 三臂（同超参、同步数），一份 --out
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import glob
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass, fields as dc_fields

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CTR_ROOT = os.path.dirname(HERE)
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.data import dataset_v5 as DS  # noqa: E402
from code.reward.ctr.data.dataset_v5 import CROSS, ID_FIELDS, INPUTS, INTER, SPLITS, TEXT_MODES  # noqa: E402
from code.reward.ctr.trainer.ctr_rm_trainer import Trainer, TrainingArguments, resolve_resume  # noqa: E402
from code.tools.train_config import apply_config, load_train_config, resolved_config_yaml  # noqa: E402

OUT_ROOT = os.path.join(DS.REPO, "tmp/output")
RUN_PAT = re.compile(r"^\d{8}_\d{6}_.+$")            # tmp/output 目录规范：YYYYMMDD_HHMMSS_任务名
METRICS4 = ("inter_auc", "cross_auc", "iso_inter_auc", "iso_cross_auc")
SEEDS = (42, 43, 44)
MONITOR_ONLY = ("log_every", "train_eval_pairs", "eval_sample_seed")   # 不进 frozen_hp 的 HP 字段
# 参与 run manifest 指纹（code_md5）的核心源文件清单：训练循环（ctr_rm_trainer.py）也在其中，
# 任一文件修改（包括注释）都会改变 manifest，使已有 seed 触发校验重跑。
CODE_FILES = (
    "data/dataset_v5.py",
    "model/ctr_rm_v5.py",
    "trainer/ctr_rm_trainer.py",
    "train/train_ctr_rm_v5.py",
    "eval/eval_harness_v5.py",
    "eval/ctr_rm_v2_eval.py",
)


# ------------------------------------------------------------------ 小工具
class Logger:
    """同时写 stdout 与 run 日志文件。"""

    def __init__(self, path=None):
        self.f = None
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        if self.f:
            self.f.write(line + "\n")
            self.f.flush()

    def close(self):
        """关闭底层日志文件句柄（若已打开）。"""
        if self.f:
            self.f.close()
            self.f = None


def J(x):
    """递归转成可 json 的类型：np 标量 → python，非有限 float → None（json 里不写 NaN）。"""
    if isinstance(x, dict):
        return {str(k): J(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [J(v) for v in x]
    if isinstance(x, np.ndarray):
        return [J(v) for v in x.tolist()]
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        x = float(x)
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    return x


def dump_json(path, obj):
    """原子写入 JSON（`.tmp` → `os.replace`，自动经 `J()` 处理 numpy/NaN）。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    # tmp 名带 pid：多进程同时写同一份 JSON（如一卡一 run 的网格共写根 settings.json）时，
    # 共用 `.tmp` 会被对方 os.replace 搬走 → FileNotFoundError（2026-12-14 sig_AB_ocr 因此挂掉）
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(J(obj), f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def read_json(path):
    """读取 UTF-8 JSON 文件并返回解析结果。"""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_jsonl(f, rec):
    """向已打开的文件句柄追加一行 JSONL 并立即 flush。"""
    f.write(json.dumps(J(rec), ensure_ascii=False) + "\n")
    f.flush()


def _model():
    from code.reward.ctr.model import ctr_rm_v5  # 懒加载：顶层不 import torch（FUSE 上的 venv 冷启动 import torch 要几十秒）
    return ctr_rm_v5


def pick_device(a):
    """根据 CLI 参数 `a.device` 解析并返回 `torch.device`；**禁止静默回落 CPU**（owner 硬规则）。

    - `--device auto`：只表示「有 CUDA 就用」，无 CUDA 直接报错（不再偷偷返回 cpu）；
    - `--device cuda*`：CUDA 不可用直接报错；
    - `--device cpu`：必须同时给 `--allow-cpu`（单测 / ≤20 步合成 smoke），并打印 `[WARN] 使用 CPU 训练`。
    """
    torch = DS._torch()
    if a.device == "auto":
        if not torch.cuda.is_available():
            raise RuntimeError("--device auto 需要 CUDA；只跑单测请显式 --device cpu --allow-cpu")
        return torch.device("cuda")
    dev = torch.device(a.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda 需要 CUDA（当前不可用）；只跑单测请显式 --device cpu --allow-cpu")
    if dev.type == "cpu":
        if not getattr(a, "allow_cpu", False):
            raise RuntimeError("--device cpu 需要同时给 --allow-cpu（训练入口禁止默认 CPU）")
        print("[WARN] 使用 CPU 训练（--allow-cpu）：仅限单测 / ≤20 步合成 smoke，不能作为训练结果", flush=True)
    return dev


def _md5_json(obj):
    s = json.dumps(J(obj), sort_keys=True, ensure_ascii=False)
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def _md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def code_md5(code_dir=None, files=CODE_FILES):
    """计算 `CODE_FILES` 各源文件的 MD5 映射 `{basename: hex}`，用于 seed manifest 一致性校验。"""
    out = {}
    strict = code_dir is None
    base = CTR_ROOT if strict else code_dir
    for fn in files:
        key = os.path.basename(fn)
        p = os.path.join(base, fn)
        if not strict and not os.path.isfile(p):
            p = os.path.join(base, key)
        if os.path.isfile(p):
            out[key] = _md5_file(p)
        elif strict:
            raise FileNotFoundError(f"code_md5 缺少文件: {p}")
    return out


def split_dir_md5(split_dir):
    """对切分目录下所有顶层文件计算 MD5 字典 `{filename: hex}`，防止切分变更后误复用旧产物。"""
    if not split_dir or not os.path.isdir(split_dir):
        return {}
    out = {}
    for e in sorted(os.scandir(split_dir), key=lambda x: x.name):
        if e.is_file():
            out[e.name] = _md5_file(e.path)
    return out


def file_fingerprint(path):
    """生成轻量文件指纹：<=16MB 算全量 MD5，大文件算 `size + mtime_ns + 首尾 64KB edge_md5` 以避免 FUSE 扫全盘。"""
    if not path or not os.path.isfile(path):
        return None
    st = os.stat(path)
    fp = {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
    if st.st_size <= 16 << 20:
        fp["md5"] = _md5_file(path)
    else:
        h = hashlib.md5()
        with open(path, "rb") as f:
            h.update(f.read(65536))
            f.seek(max(0, st.st_size - 65536))
            h.update(f.read(65536))
        fp["edge_md5"] = h.hexdigest()
    return fp


def data_fingerprints(D):
    """收集 `V5Data` 当前开关实际用到的 units / split / 特征文件（含路径 A Qwen 分片）指纹。"""
    feat = {}
    if getattr(D, "need", None):
        if D.need.get("vision"):
            feat["vision"] = file_fingerprint(D.paths.get("vision"))
        if D.need.get("title"):
            feat["title"] = file_fingerprint(D.paths.get("title"))
        if D.need.get("plan_sent"):
            feat["plan"] = file_fingerprint(D.paths.get("plan"))
        if D.need.get("ocr_sent"):
            feat["ocr"] = file_fingerprint(D.paths.get("ocr"))
        if D.need.get("plan_tok") or D.need.get("ocr_tok"):
            feat["tokens"] = file_fingerprint(D.paths.get("tokens"))
            ts = getattr(D, "tok_source", None) or {}
            if not getattr(D, "_scratch", False) and ts.get("model_dir") and ts.get("shard"):
                feat["qwen_shard"] = file_fingerprint(os.path.join(ts["model_dir"], ts["shard"]))
    return {
        "units": file_fingerprint(getattr(getattr(D, "units", None), "path", None)),
        "split": split_dir_md5(getattr(D, "split_dir", None)),
        "features": feat,
    }


def data_sources(D):
    """导出 `V5Data` 的数据源路径快照（存入 `ckpt.pt["source"]`，供 `score` 子命令自动复原路径）。"""
    return {
        "data_dir": D.data_dir,
        "split_dir": D.split_dir,
        "paths": {k: D.paths[k] for k in ("vision", "plan", "ocr", "ocr_mask", "title", "tokens") if k in D.paths},
        "qwen_dir": (getattr(D, "tok_source", None) or {}).get("model_dir"),
    }


def verify_fingerprints(expected, actual, what="ckpt"):
    """严格比对 ckpt 记录与当前数据的 units / split / 特征指纹；任一不一致直接抛 `ValueError` 拒绝静默错配。"""
    if not expected:
        return
    if expected.get("units") != actual.get("units"):
        raise ValueError(f"{what} 输入指纹不匹配：units ({expected.get('units')} vs {actual.get('units')})")
    if expected.get("split") != actual.get("split"):
        raise ValueError(f"{what} 输入指纹不匹配：split 目录文件已变化")
    ef, af = expected.get("features") or {}, actual.get("features") or {}
    for k in sorted(set(ef) | set(af)):
        if ef.get(k) != af.get(k):
            raise ValueError(f"{what} 输入指纹不匹配：特征 {k!r} 已变化")


def setup_torch(a):
    """配置 PyTorch CPU 线程数、确定性算子与 TF32 开关，并返回解析后的 `torch.device`。"""
    torch = DS._torch()
    if a.threads > 0:
        torch.set_num_threads(int(a.threads))
    det = getattr(a, "deterministic", True)
    # 确定性模式开启时强制禁用 TF32，防止 Ampere/Hopper 上 matmul 舍入差异破坏跨 run 复现
    allow_tf32 = (not det) and (not a.no_tf32)
    if det:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.use_deterministic_algorithms(False)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        torch.backends.cudnn.deterministic = bool(det)
        torch.backends.cudnn.benchmark = not bool(det)
    return pick_device(a)


def rel(p):
    """将仓库内路径转为相对 `DS.REPO` 的路径以便日志/JSON 可读；仓库外路径返回绝对路径。"""
    p = os.path.abspath(p)
    return os.path.relpath(p, DS.REPO) if p.startswith(DS.REPO + os.sep) else p


def compact_text(t):
    """将文本模式名压成目录后缀（如 `A+B` → `AB`、`C+B` → `CB`）。"""
    return {"A+B": "AB", "C+B": "CB"}.get(t, t)


def split_list(xs):
    """将可能含逗号或空格分隔的参数列表展开为扁平非空字符串列表。"""
    out = []
    for x in xs or ():
        out += [t for t in re.split(r"[,\s]+", str(x)) if t]
    return out


# ------------------------------------------------------------------ 超参
@dataclass
class HP:
    """训练超参。三臂可比靠它：除 inputs / text 外全部相同（steps 由同一份切分的 pair 数算出，也相同）。"""
    pair_type: str = "both"          # inter | both（both = inter:cross 1:1）
    alpha: float = 0.5               # isq 权重指数：w ∝ 1/n_campaign^alpha
    batch: int = 128
    lr: float = 1e-4
    wd: float = 0.1                  # 与旧实现一致：AdamW weight_decay 0.1，作用于全部可训参数
    dropout: float = 0.3
    clip: float = 5.0
    epochs: float = 2.0
    steps: int = 0                   # >0 时覆盖「epochs × pair 数 / batch」
    warmup: float = 0.05
    eval_every: int = 200
    log_every: int = 100
    train_eval_pairs: int = 20000    # train 采样 AUC 的 pair 数（0 = 全量）
    eval_sample_seed: int = 0        # train 采样与训练 seed 无关 → 各 seed / 各臂监控的是同一批 pair
    score_bs: int = 512

    def frozen(self, extra=None):
        """与臂无关、必须三臂一致的项（去掉监控类的字段）+ 其 md5。"""
        d = {k: v for k, v in asdict(self).items() if k not in MONITOR_ONLY}
        d.update(extra or {})
        s = json.dumps(d, sort_keys=True, ensure_ascii=False)
        return d, hashlib.md5(s.encode("utf-8")).hexdigest()[:10]


def make_hp(a, **over):
    """由 CLI `Namespace` 构造并校验 `HP` 实例，非法步数/batch/lr/warmup 直接 `SystemExit`。"""
    hp = HP(pair_type=a.pair_type, alpha=a.alpha, batch=a.batch, lr=a.lr, wd=a.wd, dropout=a.dropout, clip=a.clip,
            epochs=a.epochs, steps=a.steps, warmup=a.warmup, eval_every=a.eval_every, log_every=a.log_every,
            train_eval_pairs=a.train_eval_pairs, score_bs=getattr(a, "score_bs", 512))
    for k, v in over.items():
        setattr(hp, k, v)
    if hp.steps < 0:
        raise SystemExit(f"--steps 必须 >= 0（0 = 按 --epochs 自动算），收到 {hp.steps}")
    if hp.score_bs <= 0:
        raise SystemExit(f"--score-bs 必须 > 0，收到 {hp.score_bs}")
    if hp.batch <= 0 or hp.lr <= 0 or not 0 <= hp.warmup < 1 or hp.epochs <= 0 and hp.steps <= 0:
        raise SystemExit("--batch / --lr 必须 > 0，--warmup ∈ [0,1)，--epochs > 0 或给 --steps")
    return hp


def lr_factor(step, total, warm):
    """与旧实现同一个式子：前 warm 步线性升，之后 cosine 降。step 是 0 起的步号（本步更新前）。"""
    return (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


# ------------------------------------------------------------------ 打分 / 评测函数
def score_vector(D, model, units, bs=512):
    """这些 unit 的分数 → 长度 = 全部 unit 行数、其余位置 NaN 的向量（metric_aucs 按行号取、缺分会报错）。eval 模式，出来后恢复原模式。"""
    torch = DS._torch()
    was = model.training
    model.eval()
    units = np.asarray(units, np.int64)
    out = []
    with torch.no_grad():
        for i in range(0, len(units), int(bs)):
            u = torch.from_numpy(units[i:i + bs]).to(D.dev)
            out.append(model.score_units(D.unit_batch(u)).float().cpu().numpy())
    model.train(was)
    sc = np.full(D.units.n, np.nan, np.float64)
    sc[units] = np.concatenate(out) if out else np.zeros(0, np.float32)
    return sc


def fauc(d, keys):
    """"inter=0.6123 cross=0.5988"（None → n/a）。"""
    return " ".join(f"{k[:-4]}={'n/a' if d.get(k) is None else format(d[k], '.4f')}" for k in keys)


def make_train_fn(D, hp):
    """train 采样 AUC：从全部 ctr20 train pair（不限训练用的 pair_type）里固定抽 train_eval_pairs 条，各次评测同一批。"""
    T = D.pairs["train"]
    idx = D.ctr20_idx("train", "both")
    if 0 < hp.train_eval_pairs < len(idx):
        idx = np.sort(np.random.default_rng(hp.eval_sample_seed).choice(idx, hp.train_eval_pairs, replace=False))
    units = np.unique(np.concatenate([T.ua[idx], T.ub[idx]]))

    def fn(model):
        return DS.metric_aucs(T, idx, score_vector(D, model, units), None)

    fn.pair_idx = idx
    return fn


def canonical_units(D):
    """三个 split 的 unit 并集（升序去重）：val 选模与最终打分共用，保证 batch 组成完全一致。"""
    have = [sp for sp in SPLITS if len(D.pairs.get(sp, []))]
    return (np.unique(np.concatenate([getattr(D, sp + "_units") for sp in have])) if have
            else np.zeros(0, np.int64))


def make_val_fn(D, bs=512):
    """val AUC：val 全部 pair（inter / cross / overall / iso-inter / iso-cross；iso 相对 split.json 的 train_urls）。"""
    T = D.pairs["val"]
    idx = np.arange(len(T))
    units = canonical_units(D)

    def fn(model):
        return DS.metric_aucs(T, idx, score_vector(D, model, units, bs), D.train_urls)

    return fn


def auc_from_file(D, split, path):
    """从 scores_<split>.npz 读回来的分数重算 AUC（落盘对齐的自检）。"""
    T = D.pairs[split]
    u, s = DS.load_scores(path)
    sc = np.full(D.units.n, np.nan, np.float64)
    sc[u] = s
    return DS.metric_aucs(T, np.arange(len(T)), sc, None if split == "train" else D.train_urls)


def score_splits(D, model, score_bs=512, splits=("val", "test")):
    """规范打分：三个 split 的 unit 并集（升序）按固定 batch 过一遍，再按 split 切 → {split: (units, float32 分数)}。
    同一个 unit 在 scores_train / val / test 里逐位相同（eval_harness_v5 的硬性要求：分批打分时 batch 组成不同会有
    1e-7 级浮点差）；train_ctr_rm_v5.py score 复现训练时的分数也走这里。"""
    all_units = canonical_units(D)
    sc = score_vector(D, model, all_units, score_bs)
    return {sp: (np.asarray(getattr(D, sp + "_units"), np.int64), sc[getattr(D, sp + "_units")]) for sp in splits}


def _clean_cfg_dict(cfg_dict):
    d = dict(cfg_dict)
    if isinstance(d.get("tok_source"), dict):
        d["tok_source"] = {k: v for k, v in d["tok_source"].items() if k != "read_secs"}
    return d


def build_seed_manifest(D, seed, hp, steps, train_scores, seeds=None, extra=None):
    """构造单 seed 完整性指纹（含 `config_md5`、`hp_md5`、`code_md5`、`data_fingerprints`），用于断点续训判定。"""
    return {
        "seed": int(seed),
        "inputs": D.cfg.inputs,
        "text": D.cfg.text,
        "ocr": bool(D.cfg.ocr),
        "steps": int(steps),
        "seeds": [int(s) for s in (seeds if seeds is not None else [seed])],
        "train_scores": bool(train_scores),
        "config_md5": _md5_json(_clean_cfg_dict(D.cfg.to_dict())),
        "hp_md5": _md5_json(asdict(hp)),
        "code_md5": code_md5(),
        "data_fingerprints": data_fingerprints(D),
        "extra_md5": _md5_json(extra or {}),
    }


def _seed_artifacts_ok(out_dir, seed, steps, train_scores, expected_manifest, D=None):
    done = os.path.join(out_dir, "done.json")
    if not os.path.isfile(done):
        return False, "没有 done.json"
    try:
        dn = read_json(done)
    except (OSError, ValueError):
        return False, "done.json 损坏"
    if dn.get("status") != "done":
        return False, f"done.json status={dn.get('status')!r}"
    if dn.get("manifest") != expected_manifest:
        return False, "manifest 不一致（配置/代码/split/特征/seeds/steps 已变化）"
    if dn.get("best_step") is None or dn.get("seed") != int(seed) or dn.get("steps") != int(steps):
        return False, "done.json 字段无效"
    score_splits_req = ["val", "test"] + (["train"] if train_scores else [])
    req = ["ckpt.pt", "train_log.jsonl", "val_log.jsonl", "metrics.json"] + [f"scores_{sp}.npz" for sp in score_splits_req]
    for fn in req:
        p = os.path.join(out_dir, fn)
        if not os.path.isfile(p) or os.path.getsize(p) == 0:
            return False, f"缺少或空产物 {fn}"
    try:
        m = read_json(os.path.join(out_dir, "metrics.json"))
    except (OSError, ValueError):
        return False, "metrics.json 损坏"
    if m.get("seed") != int(seed) or m.get("steps") != int(steps) or (m.get("select") or {}).get("best_step") is None:
        return False, "metrics.json 字段无效"
    for fn in ("train_log.jsonl", "val_log.jsonl"):
        p = os.path.join(out_dir, fn)
        try:
            with open(p, encoding="utf-8") as f:
                lines = [ln.strip() for ln in f if ln.strip()]
            if not lines:
                return False, f"{fn} 为空"
            json.loads(lines[-1])
        except (OSError, ValueError) as e:
            return False, f"{fn} 损坏或末行截断（{type(e).__name__}: {e}）"
    ckpt_p = os.path.join(out_dir, "ckpt.pt")
    try:
        torch = DS._torch()
        M = _model()
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        if not isinstance(ck, dict) or not isinstance(ck.get("model"), dict) or not ck["model"] or not isinstance(ck.get("config"), dict):
            return False, "ckpt.pt 缺少有效 model state_dict 或 config"
        cfg = DS.V5Config.from_dict(ck["config"])
        need_frozen_tok = cfg.use_tokens and (cfg.use_plan or cfg.use_ocr) and not cfg.tok_scratch
        if D is not None:
            model = M.CTRRewardModelV5(cfg, tok_table=D.tok_table)
            model.load_state_dict(ck["model"], strict=True)
        elif not need_frozen_tok:
            model = M.CTRRewardModelV5(cfg)
            model.load_state_dict(ck["model"], strict=True)
    except Exception as e:  # noqa: BLE001
        return False, f"ckpt.pt 损坏或不兼容（{type(e).__name__}: {e}）"
    for sp in score_splits_req:
        sp_p = os.path.join(out_dir, f"scores_{sp}.npz")
        try:
            u, s = DS.load_scores(sp_p)
            if u.ndim != 1 or s.ndim != 1 or len(u) == 0 or len(u) != len(s) or not bool(np.isfinite(s).all()):
                return False, f"scores_{sp}.npz 长度不一致或含非有限分数"
            if D is not None:
                exp_u = np.asarray(getattr(D, sp + "_units"), np.int64)
                if len(u) != len(exp_u) or not np.array_equal(np.sort(u), np.sort(exp_u)):
                    return False, f"scores_{sp}.npz unit 集合与 {sp} split 不一致"
        except Exception as e:  # noqa: BLE001
            return False, f"scores_{sp}.npz 损坏（{type(e).__name__}: {e}）"
    return True, "ok"


# ------------------------------------------------------------------ 单个 seed 的训练
def train_one(D, seed, out_dir, hp, log=print, val_fn=None, train_fn=None, train_scores=True, score_bs=512,
              extra=None, redo=False, seeds=None, resume="", state_every=0):
    """train 一个 seed：val inter-AUC 选模 → best ckpt → scores_{val,test[,train]}.npz + metrics.json + done.json。
    val_fn / train_fn 可注入（单测用）：(model) → 指标 dict，val 的至少含 inter_auc。返回 metrics dict。"""
    torch = DS._torch()
    M = _model()
    dev = D.dev
    T = D.pairs["train"]
    os.makedirs(out_dir, exist_ok=True)
    done = os.path.join(out_dir, "done.json")
    mp = os.path.join(out_dir, "metrics.json")

    # ---- 数据侧：参与训练的 pair、isq 权重、步数
    tr_all = D.ctr20_idx("train", "both")
    tr_use = D.ctr20_idx("train", hp.pair_type)
    if int(hp.steps) < 0:
        raise ValueError(f"steps 不能为负数：{hp.steps}")
    steps = int(hp.steps) or DS.plan_steps(T, tr_all, hp.pair_type, hp.batch, hp.epochs)
    if steps <= 0:
        raise ValueError(f"steps 必须 > 0，收到 {steps}")
    seed_man = build_seed_manifest(D, seed, hp, steps, train_scores, seeds=seeds, extra=extra)
    if not redo:
        ok, why = _seed_artifacts_ok(out_dir, seed, steps, train_scores, seed_man, D=D)
        if ok:
            log(f"skip {rel(out_dir)}（manifest 与产物校验通过；重跑加 --redo）")
            return read_json(mp)
        if os.path.isfile(done):
            log(f"重训 {rel(out_dir)}（{why}）")
    for p in (done,):                                  # 先撤掉旧的完成标记，中途挂了不会被当成已完成
        if os.path.isfile(p):
            os.remove(p)
    t_all = time.time()

    w_np, n_camp = DS.isq_weights(T, tr_use, hp.alpha)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = M.CTRRewardModelV5(D.cfg, tok_table=D.tok_table).to(dev)
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=hp.lr, weight_decay=hp.wd)
    warm = max(1, int(hp.warmup * steps))
    base_lrs = [g["lr"] for g in opt.param_groups]
    rng = np.random.default_rng(seed)
    stream = DS.PairStream({INTER: tr_use[T.ptype[tr_use] == INTER], CROSS: tr_use[T.ptype[tr_use] == CROSS]},
                           hp.batch, hp.pair_type, rng)
    # PairStream.next() 给的是 pair 在 train_pairs 里的行号（tr_use 的值），所以查表数组按行号铺满整个 train split
    w_all = np.zeros(len(T), np.float32)
    w_all[tr_use] = w_np                                       # 不参与训练的 pair 权重为 0，也不会被取到
    t_ua = torch.from_numpy(T.ua).to(dev)
    t_ub = torch.from_numpy(T.ub).to(dev)
    t_y = torch.from_numpy(T.y == 1).to(dev)
    t_w = torch.from_numpy(w_all).to(dev)
    custom_val = val_fn is not None
    val_fn = val_fn or make_val_fn(D, score_bs)
    train_fn = train_fn or make_train_fn(D, hp)
    log(f"[s{seed}] 可训参数 {model.n_params:,}；训练 pair {len(tr_use):,}（{hp.pair_type}），isq 权重 "
        f"[{w_np.min():.3f}, {w_np.max():.3f}]，campaign {int((n_camp > 0).sum()):,}；steps {steps}（warmup {warm}），"
        f"batch {hp.batch}，device {dev}")
    rows, summ = DS.structure_table(D.cfg)
    log("[s%d] 结构：%s" % (seed, " | ".join(f"{r['name']}:{r['params']:,}" for r in rows if r.get("trainable"))))

    # ---- 循环（委托给 HF 形态 Trainer.train()，数值与日志行为逐行等价）
    ckpt = os.path.join(out_dir, "ckpt.pt")
    tr_args = TrainingArguments(
        output_dir=out_dir,
        per_device_train_batch_size=hp.batch,
        learning_rate=hp.lr,
        weight_decay=hp.wd,
        num_train_steps=steps,
        warmup=hp.warmup,
        logging_steps=hp.log_every,
        eval_steps=hp.eval_every,
        save_steps=hp.eval_every,
        seed=seed,
        max_grad_norm=hp.clip,
        score_bs=score_bs,
        state_every=int(state_every or 0), clean_state=True,
    )
    trainer = Trainer(
        model=model,
        args=tr_args,
        train_dataset={"D": D, "stream": stream, "t_ua": t_ua, "t_ub": t_ub, "t_y": t_y, "t_w": t_w},
        compute_loss=M.pairwise_bce,
        optimizer=opt,
        log_fn=log,
        val_fn=val_fn,
        train_fn=train_fn,
        n_train_pairs=len(tr_use),
        metrics4=METRICS4,
        ckpt_meta={
            "hp": asdict(hp),
            "source": data_sources(D),
            "fingerprints": seed_man["data_fingerprints"],
            "extra": extra or {},
            "seed_man": seed_man,
        },
    )
    resume_path, resume_why = resolve_resume(resume, out_dir, redo=bool(redo))
    if resume_why:
        log(f"[resume] {resume_why}")
    tr_res = trainer.train(resume_from_checkpoint=resume_path,
                           resume_auto=(str(resume).strip() == "auto" and not redo))
    best_step = tr_res["best_step"]
    best_val = tr_res["best_val_inter_auc"]
    n_eval = tr_res["n_eval"]
    train_secs = tr_res["train_secs"]
    eval_secs = tr_res["eval_secs"]
    step_secs = tr_res["step_secs"]
    del opt, model, trainer
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # ---- best ckpt → 分数（三个 split 的 unit 并集一遍打完再切，同一 unit 在各文件里逐位相同）
    model = M.load_ckpt(ckpt, tok_table=D.tok_table, device=dev)[0]
    res = {"seed": int(seed), "inputs": D.cfg.inputs, "text": D.cfg.text, "ocr": bool(D.cfg.ocr),
           "pair_type": hp.pair_type, "steps": steps, "batch": hp.batch,
           "select": {"metric": "val_inter_auc", "mode": "max", "rule": "val inter-AUC 严格更优才换 ckpt；并列保留更早的 step",
                      "best_step": best_step, "best_val_inter_auc": best_val, "n_evals": n_eval,
                      "fallback_final": False}}
    want = ["val", "test"] + (["train"] if train_scores else [])
    scored = score_splits(D, model, score_bs, want)
    for sp in want:
        units, s = scored[sp]
        path = os.path.join(out_dir, f"scores_{sp}.npz")
        DS.save_scores(path, units, s)
        sc = np.full(D.units.n, np.nan, np.float64)
        sc[units] = s
        res[sp] = J(DS.metric_aucs(D.pairs[sp], np.arange(len(D.pairs[sp])), sc, None if sp == "train" else D.train_urls))
        again = auc_from_file(D, sp, path)
        res[sp]["from_file"] = {k: again[k] for k in again if k.endswith("_auc")}
        if sp == "val":
            res["select"]["val_inter_auc_from_file"] = again.get("inter_auc")
            if not custom_val and best_val is not None and (again.get("inter_auc") is None or abs(again["inter_auc"] - best_val) > 1e-6):
                raise RuntimeError(
                    f"[s{seed}] ckpt.pt 复原后的 val inter-AUC（{again.get('inter_auc')}）与选模记录（{best_val}）不一致"
                )
    res["n_params_trainable"] = model.n_params
    res["secs"] = {"train": round(train_secs - eval_secs, 1), "eval": round(eval_secs, 1),         # train = 纯训练步
                   "total": round(time.time() - t_all, 1), "per_step": round(step_secs / max(1, steps), 4)}
    dump_json(mp, res)
    dump_json(done, {"status": "done", "seed": int(seed), "steps": steps, "best_step": best_step,
                     "best_val_inter_auc": best_val, "manifest": seed_man,
                     "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), **res["secs"]})
    del model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    log(f"[s{seed}] best@{best_step}: val " + fauc(res["val"], METRICS4) + " | test " + fauc(res["test"], METRICS4)
        + f"  → {rel(out_dir)}")
    return res


# ------------------------------------------------------------------ harness 对接
def run_harness(split_dir, score_files, a, model_dir, log, expected_seeds=None):
    """调 eval_harness_v5（import 或子进程）→ <model_dir>/eval_v5.json + eval_v5_report.md。失败返回 (None, 原因)。"""
    if a.eval_harness == "off" or not score_files:
        return None, "off" if a.eval_harness == "off" else "没有分数文件"
    out_json = os.path.join(model_dir, "eval_v5.json")
    out_md = os.path.join(model_dir, "eval_v5_report.md")
    os.makedirs(model_dir, exist_ok=True)                 # harness 的 write_report 不建目录
    t0 = time.time()
    try:
        if a.eval_harness == "import":
            from code.reward.ctr.eval import eval_harness_v5 as H
            res = H.evaluate(split_dir, score_files, B=a.eval_B, seed=a.eval_seed, cluster=a.eval_cluster, quiet=True)
            H.write_report(out_md, res["metrics"], res["meta"], {w: list(res["metrics"][w]) for w in res["metrics"]})
            dump_json(out_json, res)
        else:
            cmd = [sys.executable, os.path.join(os.path.dirname(HERE), "eval", "eval_harness_v5.py"), "--split-dir", os.path.abspath(split_dir),
                   "--scores", *score_files, "--out", out_json, "--report", out_md, "--B", str(a.eval_B),
                   "--seed", str(a.eval_seed), "--cluster", a.eval_cluster]
            log("[harness] " + " ".join(cmd))
            r = subprocess.run(cmd, cwd=DS.REPO, capture_output=True, text=True)      # 子进程输出进 train.log，不混进 stdout
            if r.returncode != 0:
                raise RuntimeError(f"eval_harness_v5 退出码 {r.returncode}：{(r.stderr or '').strip()[-800:]}")
            if r.stdout.strip():
                log("[harness] " + r.stdout.strip().replace("\n", "\n[harness] ")[:4000])
            res = read_json(out_json)
        got_seeds = {int(s) for s in (res.get("meta") or {}).get("seeds") or []}
        if expected_seeds is not None:
            exp_seeds = {int(s) for s in expected_seeds}
            if got_seeds != exp_seeds:
                raise RuntimeError(f"harness seed 集合不一致：期望 {sorted(exp_seeds)}，实际 {sorted(got_seeds)}")
        for w in ("val", "test"):
            wm = (res.get("metrics") or {}).get(w) or {}
            for m in METRICS4:
                pt = (wm.get(m) or {}).get("point")
                if m not in wm or pt is None or isinstance(pt, bool) or not isinstance(pt, (int, float)) or not math.isfinite(float(pt)):
                    raise RuntimeError(f"harness 缺少或非有限指标 {w}/{m}：{pt!r}")
                for s in (expected_seeds or got_seeds):
                    ps = ((wm[m] or {}).get("per_seed") or {}).get(str(int(s)))
                    spt = ps.get("point") if ps else None
                    if not ps or spt is None or isinstance(spt, bool) or not isinstance(spt, (int, float)) or not math.isfinite(float(spt)):
                        raise RuntimeError(f"harness 缺少或非有限 seed={s} 的指标 {w}/{m}：{spt!r}")
    except Exception as e:  # noqa: BLE001
        for p in (out_json, out_md):
            if os.path.isfile(p):
                os.remove(p)
        log(f"[harness] 校验/调用失败（{type(e).__name__}: {e}）")
        return None, f"failed: {type(e).__name__}: {e}"
    log(f"[harness] {len(score_files)} 个分数文件, seeds={res['meta']['seeds']}, B={a.eval_B}, cluster={a.eval_cluster}"
        f" → {rel(out_json)}（{time.time() - t0:.0f}s）")
    return res, "ok"


def _is_finite_num(x):
    return x is not None and not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(float(x))


def attach_harness(res, status, seed, metrics, log):
    """把 harness 里这个 seed 的 val/test 指标（点估计 + CI）并进 metrics.json，并与自算点估计对账。"""
    if status == "off":
        metrics["harness"] = {"status": "off", "has_ci": False, "note": "eval_harness=off，无 bootstrap CI"}
        return
    metrics["harness"] = {"status": status}
    if not res:
        return
    hv = {}
    for w in ("val", "test"):
        hv[w] = {}
        for m, v in (res["metrics"].get(w) or {}).items():
            ps = (v.get("per_seed") or {}).get(str(seed)) if isinstance(v, dict) else None
            if ps and ps.get("point") is not None:
                hv[w][m] = {"point": ps["point"], "ci95": ps.get("ci95"), "half_width": ps.get("half_width"),
                            "n_pairs": v.get("n_pairs")}
        for m in METRICS4:
            if m not in hv[w]:
                raise ValueError(f"harness 结果里缺少 seed={seed} 的指标 {w}/{m}")
    bad = []
    for w in ("val", "test"):
        for m in METRICS4:
            opt = ((res["metrics"].get(w) or {}).get(m) or {}).get("point")
            if not _is_finite_num(opt):
                bad.append(f"{w}/{m}: harness 总体 point 非有限 {opt!r}")
        for m, v in hv[w].items():
            pt = v.get("point")
            own = (metrics.get(w) or {}).get(m)
            if not _is_finite_num(pt):
                bad.append(f"{w}/{m}: harness per_seed point 非有限 {pt!r}")
                continue
            if own is None and m in METRICS4:
                bad.append(f"{w}/{m}: 自算 point 缺失/非有限 {own!r}")
                continue
            if own is not None:
                if not _is_finite_num(own):
                    bad.append(f"{w}/{m}: 自算 point 非有限 {own!r}")
                elif abs(float(own) - float(pt)) > 1e-9:
                    bad.append(f"{w}/{m}: harness {float(pt):.6f} vs 自算 {float(own):.6f}")
    actual_ci = any(bool((hv[w].get(m) or {}).get("ci95")) for w in ("val", "test") for m in METRICS4)
    b_val = int((res.get("meta") or {}).get("B") or 0)
    has_ci = (status == "ok") and (not bad) and (b_val > 0) and actual_ci
    metrics["harness"].update({"B": res["meta"].get("B"), "cluster": res["meta"].get("cluster"),
                               "bootstrap_seed": res["meta"].get("bootstrap_seed"), "file": "eval_v5.json",
                               "has_ci": has_ci,
                               "cross_check": "ok" if not bad else {"mismatch": bad}, **hv})
    if bad:
        log(f"[harness] 警告：点估计与自算不一致 → {bad}")


# ------------------------------------------------------------------ train：一个输入臂 / 汇总
def build_data(a, inputs, text, id_fields, log, features=True, ocr=None):
    """按 CLI 参数与输入臂开关构造 `V5Data` 实例。"""
    use_ocr = (getattr(a, "ocr", "off") == "on") if ocr is None else bool(ocr)
    return DS.V5Data(data_dir=a.data_dir, split_dir=a.split_dir, inputs=inputs, text=text, id_fields=tuple(id_fields),
                     id_min_freq=a.id_min_freq, tok_min_freq=a.tok_min_freq, max_tokens=a.max_tokens,
                     max_n=getattr(a, "max_n", DS.MAX_IMAGES), paths=feature_paths(a), qwen_dir=a.qwen_dir,
                     workers=a.workers, features=features, log=log, ocr=use_ocr,
                     vision_encoder=getattr(a, "vision_encoder", "siglip384"),
                     vision_mode=getattr(a, "vision_mode", "dual"),
                     vision_dropout=float(getattr(a, "vision_dropout", 0.05)),
                     attn_dropout=float(getattr(a, "attn_dropout", 0.10)),
                     drop_path=float(getattr(a, "drop_path", 0.10)),
                     modality_dropout=float(getattr(a, "modality_dropout", 0.0)),
                     plan_xattn=bool(getattr(a, "plan_xattn", False)), gate=bool(getattr(a, "gate", False)),
                     text_encoder=getattr(a, "text_encoder", "clip"))


def feature_paths(a):
    """默认特征路径 + CLI 覆盖（--vision-npz ... --tokens-npz / --plan-dir / --ocr-lines）。

    视觉那一格跟随 `--vision-encoder`：siglip384（默认）→ `feature/20261211_img_siglip384/vision_pooled.npz`，
    clipL14 → 旧 CLIP 基线 npz。`--vision-npz` 一旦显式给出就覆盖上面的默认。
    """
    p = DS.default_paths(a.data_dir, getattr(a, "vision_encoder", "siglip384"),
                         getattr(a, "text_encoder", "clip"))
    for key in ("vision", "plan", "ocr", "title", "tokens", "ocr_mask"):
        v = getattr(a, key + "_npz", None)
        if v:
            p[key] = v
    for key, attr in (("plan_dir", "plan_dir_path"), ("ocr_lines", "ocr_lines_path")):
        v = getattr(a, attr, None)
        if v:
            p[key] = v
    return p


def id_fields_of(a):
    """从默认 `ID_FIELDS` 剔除 `--drop-id-fields` 指定的消融字段并校验字段名合法性。"""
    drop = set(split_list(a.drop_id_fields))
    bad = drop - set(ID_FIELDS)
    if bad:
        raise SystemExit(f"--drop-id-fields 里有未知字段 {sorted(bad)}；可选 {ID_FIELDS}")
    return [f for f in ID_FIELDS if f not in drop]


def model_name(a, inputs):
    """模型目录名：默认 = 臂名[_ocr][_text（非默认时）][_inter][_tag]。text 先规范化（c+b 与 C+B 是同一个名字）。"""
    text = DS.norm_text(a.text)
    ocr_tag = "_ocr" if (inputs == "both" and getattr(a, "ocr", "off") == "on") else ""
    n = a.name or (inputs + ocr_tag + ("" if text == "A+B" else "_" + compact_text(text))
                   + ("" if a.pair_type == "both" else "_inter"))
    return n + (f"_{a.tag}" if a.tag else "")


def run_arm(a, inputs, out_root, run_settings, log):
    """执行单个输入臂（img/plan/both）的全部 seed 训练、`eval_harness_v5` 评测与点估计交叉校验，并更新 `run_settings`。"""
    torch = DS._torch()
    t0 = time.time()
    name = model_name(a, inputs)
    model_dir = os.path.join(out_root, name)
    os.makedirs(model_dir, exist_ok=True)
    for stale in ("eval_v5.json", "eval_v5_report.md"):
        sp = os.path.join(model_dir, stale)
        if os.path.isfile(sp):
            os.remove(sp)
    lg = Logger(os.path.join(model_dir, "train.log"))
    use_ocr = (inputs == "both" and getattr(a, "ocr", "off") == "on")
    lg(f"==== inputs={inputs} text={a.text} ocr={use_ocr} pair_type={a.pair_type} → {rel(model_dir)}")
    D = build_data(a, inputs, a.text, id_fields_of(a), lg, ocr=use_ocr)
    dev = D.to(setup_torch(a)).dev
    if dev.type == "cpu":
        lg("[WARN] 使用 CPU 训练（--allow-cpu）：仅限单测 / ≤20 步合成 smoke，不能作为训练结果")
    hp = make_hp(a)
    hp.steps = hp.steps or DS.plan_steps(D.pairs["train"], D.ctr20_idx("train", "both"), hp.pair_type, hp.batch, hp.epochs)
    D.cfg = dataclasses.replace(D.cfg, dropout=hp.dropout, id_init_std=a.id_init_std,
                                missing_learnable=not a.missing_pad_zero,
                                # 视觉正则只对 dual 分支生效；pool 分支不读这三个字段（逐位回退不受影响）
                                vision_dropout=float(getattr(a, "vision_dropout", D.cfg.vision_dropout)),
                                attn_dropout=float(getattr(a, "attn_dropout", D.cfg.attn_dropout)),
                                drop_path=float(getattr(a, "drop_path", D.cfg.drop_path)))
    rows, summ = DS.structure_table(D.cfg)
    frozen, frozen_md5 = hp.frozen({
        "id_fields": list(D.id_fields), "id_min_freq": a.id_min_freq, "tok_min_freq": a.tok_min_freq,
        "max_tokens": D.max_tokens, "max_n": D.max_n, "missing_pad_zero": a.missing_pad_zero,
        "id_init_std": a.id_init_std, "no_tf32": bool(a.no_tf32),
        "deterministic": bool(getattr(a, "deterministic", True)), "seeds": [int(s) for s in a.seeds],
    })
    n_by = {s: D.pairs[s].summary() for s in D.pairs}
    settings = {
        "task": "CTR RM v5", "spec": "shared_context/code_dev/20261208_1715_ctr_v5_model.md",
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "inputs": inputs, "text": a.text, "ocr": use_ocr,
        "text_encoder": D.text_encoder,
        "pair_type": hp.pair_type, "seeds": list(a.seeds), "hp": asdict(hp), "frozen_hp": frozen, "frozen_hp_md5": frozen_md5,
        "fusion": {"modality_dropout": float(getattr(a, "modality_dropout", 0.0)),
                   "plan_xattn": bool(getattr(a, "plan_xattn", False)), "gate": bool(getattr(a, "gate", False))},
        "select": "按 val inter-AUC 最优存 ckpt（严格更优才换，并列保留更早 step）",
        "data": {"split_dir": rel(a.split_dir), "data_dir": rel(a.data_dir), "n_units": D.units.n, "n_awemes": len(D.awemes),
                 "n_train_urls": len(D.train_urls), "splits": n_by,
                 "n_units_by_split": {"train": len(D.train_units), "val": len(D.val_units), "test": len(D.test_units)},
                 "id_cards": D.cards, "id_dims": D.dims, "paths": {k: rel(v) for k, v in D.paths.items()},
                 "tok_vocab": int(D.tok_vocab), "tok_table": D.tok_source, "features": D.stats},
        "need": dict(D.need), "structure": {"rows": rows, "summary": summ},
        "args": {k: (rel(v) if isinstance(v, str) and v.startswith(DS.REPO) else v) for k, v in vars(a).items()},
        "torch": torch.__version__, "device": str(dev)}
    dump_json(os.path.join(model_dir, "settings.json"), settings)
    lg(f"[data] {D.units.n:,} unit / {len(D.awemes):,} aweme；train {n_by['train']['n_pairs']:,} pair（ctr20 inter "
       f"{n_by['train']['n_ctr20_inter']:,} / cross {n_by['train']['n_ctr20_cross']:,}），val {n_by['val']['n_pairs']:,}，"
       f"test {n_by['test']['n_pairs']:,}；steps {hp.steps}；装载 {time.time() - t0:.0f}s")
    lg("[struct] " + " | ".join(f"{r['name']}:{r['params']:,}" for r in rows if r.get("trainable"))
       + f" || 可训合计 {summ['n_params_trainable']:,}（id_emb {summ['n_params_id_emb']:,}）fused {summ['fused_dim']}"
       + (f"；frozen table {summ['n_frozen_values']:,} 值" if summ["n_frozen_values"] else ""))

    results = {}
    for seed in a.seeds:
        res = train_one(D, seed, os.path.join(model_dir, f"seed{seed}"), hp, log=lg, train_scores=a.train_scores,
                        score_bs=a.score_bs, redo=a.redo, seeds=a.seeds,
                        resume=getattr(a, "resume", ""), state_every=getattr(a, "state_every", 0),
                        extra={"dropout": hp.dropout, "missing_learnable": not a.missing_pad_zero, "id_init_std": a.id_init_std,
                               "no_tf32": bool(a.no_tf32), "deterministic": bool(getattr(a, "deterministic", True)),
                               # 融合结构开关也进 manifest：改了开关但输出目录不变时必须重训，不能误判"已完成"
                               "fusion": {"modality_dropout": float(getattr(a, "modality_dropout", 0.0)),
                                          "plan_xattn": bool(getattr(a, "plan_xattn", False)),
                                          "gate": bool(getattr(a, "gate", False))},
                               "data_args": {"id_min_freq": a.id_min_freq, "tok_min_freq": a.tok_min_freq,
                                             "max_tokens": D.max_tokens, "max_n": D.max_n}})
        if res:
            results[seed] = res
    want_splits = ["val", "test"] + (["train"] if a.train_scores else [])
    files = []
    for seed in a.seeds:
        for sp in want_splits:
            p = os.path.join(model_dir, f"seed{seed}", f"scores_{sp}.npz")
            if not os.path.isfile(p):
                raise FileNotFoundError(f"缺少期望 seed={seed} 的分数文件：{p}")
            files.append(p)
    res_h, status = run_harness(a.split_dir, files, a, model_dir, lg, expected_seeds=a.seeds)
    for seed, r in results.items():
        attach_harness(res_h, status, seed, r, lg)
        dump_json(os.path.join(model_dir, f"seed{seed}", "metrics.json"), r)
    if res_h:
        for w in ("val", "test"):
            lg(f"[eval {w}] " + "  ".join(
                f"{m}={res_h['metrics'][w][m]['point']:.4f}" + (f"[{res_h['metrics'][w][m]['ci95'][0]:.4f},"
                                                                f" {res_h['metrics'][w][m]['ci95'][1]:.4f}]"
                                                                if res_h['metrics'][w][m].get("ci95") else "")
                for m in METRICS4 if (res_h["metrics"][w].get(m) or {}).get("point") is not None))
    bad_cc = {s: r["harness"].get("cross_check") for s, r in results.items()
              if a.eval_harness != "off" and r["harness"].get("cross_check") != "ok"}
    eval_failed = (a.eval_harness != "off") and (status != "ok" or not res_h or bool(bad_cc))
    arm_status = "eval_failed" if eval_failed else "done"
    seeds_done = sorted(int(s) for s in results)
    has_actual_ci = bool(
        res_h
        and int((res_h.get("meta") or {}).get("B") or 0) > 0
        and any(bool((((res_h.get("metrics") or {}).get(w) or {}).get(m) or {}).get("ci95"))
                for w in ("val", "test") for m in METRICS4)
    )
    has_ci = (a.eval_harness != "off") and (not eval_failed) and (int(getattr(a, "eval_B", 0)) > 0) and has_actual_ci
    settings.update(status=arm_status, seeds_done=seeds_done, harness=status, has_ci=has_ci,
                    finished_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    dump_json(os.path.join(model_dir, "settings.json"), settings)
    if eval_failed:
        lg.close()
        del D
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        raise RuntimeError(f"{name}: harness 校验失败（status={status}, bad_cross_check={bad_cc}）")
    run_settings["arms"][name] = {"model_dir": rel(model_dir), "inputs": inputs, "text": a.text, "ocr": use_ocr,
                                  "steps": hp.steps, "hp": asdict(hp), "frozen_hp_md5": frozen_md5,
                                  "n_params_trainable": summ["n_params_trainable"], "harness": status,
                                  "has_ci": has_ci,
                                  "seeds": {int(s): {"best_step": r["select"]["best_step"],
                                                     "best_val_inter_auc": r["select"]["best_val_inter_auc"],
                                                     "test": {k: r["test"].get(k) for k in METRICS4},
                                                     "val": {k: r["val"].get(k) for k in METRICS4}} for s, r in results.items()}}
    lg(f"==== {inputs} 完成：{len(results)}/{len(a.seeds)} 个 seed，{time.time() - t0:.0f}s，harness={status}")
    lg.close()
    del D
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return results


def write_arms_summary(out_root, log, expected_seeds=None):
    """<out>/<arm>/eval_v5.json + seed*/metrics.json → arms_summary.md / .json（三臂同表；分几次跑进同一个 --out 也能汇总）。"""
    exp_seeds = {int(s) for s in expected_seeds} if expected_seeds is not None else None
    arms = {}
    excluded = []
    for d in sorted(glob.glob(os.path.join(out_root, "*"))):
        if not os.path.isdir(d):
            continue
        if not os.path.isfile(os.path.join(d, "settings.json")) and not glob.glob(os.path.join(d, "seed*")):
            continue
        arm_name = os.path.basename(d)
        ev, st_p = os.path.join(d, "eval_v5.json"), os.path.join(d, "settings.json")
        if not os.path.isfile(st_p):
            excluded.append({"arm": arm_name, "reason": "缺少 settings.json"})
            continue
        try:
            st = read_json(st_p)
        except (OSError, ValueError):
            excluded.append({"arm": arm_name, "reason": "settings.json 损坏"})
            continue
        if st.get("status") != "done":
            excluded.append({"arm": arm_name, "reason": f"settings.status={st.get('status')!r} != 'done'"})
            continue
        want_seeds = exp_seeds if exp_seeds is not None else (
            {int(x) for x in st["seeds"]} if st.get("seeds") is not None else None
        )
        seeds = {}
        for sd in sorted(glob.glob(os.path.join(d, "seed*"))):
            if not os.path.isdir(sd):
                continue
            seed_label = os.path.basename(sd)
            dn_p = os.path.join(sd, "done.json")
            mp = os.path.join(sd, "metrics.json")
            if not os.path.isfile(dn_p):
                excluded.append({"arm": arm_name, "seed": seed_label, "reason": "缺少 done.json"})
                continue
            try:
                dn = read_json(dn_p)
            except (OSError, ValueError):
                excluded.append({"arm": arm_name, "seed": seed_label, "reason": "done.json 损坏"})
                continue
            if dn.get("status") != "done":
                excluded.append({"arm": arm_name, "seed": seed_label, "reason": f"done.json status={dn.get('status')!r} != 'done'"})
                continue
            if not os.path.isfile(mp):
                excluded.append({"arm": arm_name, "seed": seed_label, "reason": "缺少 metrics.json"})
                continue
            try:
                m = read_json(mp)
            except (OSError, ValueError):
                excluded.append({"arm": arm_name, "seed": seed_label, "reason": "metrics.json 损坏"})
                continue
            s_int = int(m["seed"])
            if want_seeds is not None and s_int not in want_seeds:
                excluded.append({"arm": arm_name, "seed": s_int, "reason": f"seed={s_int} 不在本次 seeds {sorted(want_seeds)} 中"})
                continue
            seeds[str(s_int)] = m
        if not seeds:
            excluded.append({"arm": arm_name, "reason": "没有符合条件的已完成 seed"})
            continue
        harness_off = st.get("harness") == "off"
        all_seed_harness_ok = all(
            (s.get("harness") or {}).get("status") == "ok" and (s.get("harness") or {}).get("cross_check") == "ok"
            for s in seeds.values()
        )
        ev_data = None
        if not harness_off and st.get("harness") == "ok" and all_seed_harness_ok and os.path.isfile(ev):
            try:
                ev_data = read_json(ev)
            except (OSError, ValueError):
                ev_data = None
        has_ci = bool(
            ev_data is not None
            and st.get("has_ci")
            and int((ev_data.get("meta") or {}).get("B") or 0) > 0
            and any(bool((((ev_data.get("metrics") or {}).get(w) or {}).get(m) or {}).get("ci95"))
                    for w in ("val", "test") for m in METRICS4)
        )
        arm_st = {k: st.get(k) for k in ("inputs", "text", "ocr", "pair_type", "hp", "frozen_hp", "frozen_hp_md5", "harness")}
        arm_st["has_ci"] = has_ci
        arms[arm_name] = {
            "model_dir": rel(d), "eval_v5": ev_data, "seeds": seeds,
            "settings": arm_st}
    if not arms and not excluded:
        return None
    lines = ["# CTR RM v5 输入臂对比", "", f"run 根目录：`{rel(out_root)}`", ""]
    if arms:
        lines += ["| arm | seeds | best step | val inter-AUC | test inter-AUC | test cross-AUC | test iso-inter-AUC | "
                  "test iso-cross-AUC | 可训参数 | steps | frozen_hp |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for n, A in arms.items():
            ss = A["seeds"]
            bs = [s["select"]["best_step"] for s in ss.values() if (s.get("select") or {}).get("best_step") is not None]
            val = [s["val"]["inter_auc"] for s in ss.values() if (s.get("val") or {}).get("inter_auc") is not None]
            cells = [n, ",".join(ss.keys()), f"{np.mean(bs):.0f}" if bs else "-",
                     f"{np.mean(val):.4f} ± {np.std(val, ddof=1):.4f}" if len(val) > 1 else (f"{val[0]:.4f}" if val else "-")]
            for m in METRICS4:
                v = ((A["eval_v5"] or {}).get("metrics", {}).get("test", {}) or {}).get(m) or {}
                cells.append(f"{v['point']:.4f}" + (f" [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]" if v.get("ci95") else "")
                             if v.get("point") is not None else "-")
            npar = next((s.get("n_params_trainable") for s in ss.values() if s.get("n_params_trainable")), None)
            steps = sorted({(A["settings"].get("hp") or {}).get("steps")} - {None})
            cells += [f"{npar:,}" if npar else "-", (f"{steps[0]:,}" if steps else "-"), A["settings"].get("frozen_hp_md5") or "-"]
            lines.append("| " + " | ".join(str(c) for c in cells) + " |")
        md5s = {A["settings"].get("frozen_hp_md5") for A in arms.values()} - {None}
        if len(arms) > 1:
            lines += ["", "- frozen_hp " + ("三臂一致（md5 `%s`）" % md5s.pop() if len(md5s) == 1
                                           else "**不一致**：" + ", ".join(sorted(md5s)))]
    else:
        lines.append("（无符合条件的已完成输入臂）")
    off_arms = [n for n, A in arms.items() if A["settings"].get("harness") == "off"]
    if off_arms:
        lines += ["", f"- `--eval-harness off`（显式允许无 CI）：{', '.join(off_arms)}"]
    if excluded:
        lines += ["", "## Excluded", ""]
        for ex in excluded:
            who = f"{ex['arm']}/{ex['seed']}" if "seed" in ex else ex["arm"]
            lines.append(f"- `{who}`：{ex['reason']}")
    lines += ["", "- test 四项 = eval_harness_v5 的逐 seed 均值与 95% bootstrap CI（eval_v5.json；`--eval-B 0` 时无 CI）。",
              "- val inter-AUC / best step = 各 seed 选模那一步的值（seed 均值 ± 样本标准差）。",
              "- `-` = 缺（该 seed 没训完、或 harness 没跑：`--eval-harness off`）。", ""]
    out_obj = dict(arms)
    if excluded:
        out_obj["excluded"] = excluded
    dump_json(os.path.join(out_root, "arms_summary.json"), out_obj)
    with open(os.path.join(out_root, "arms_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log("[arms] " + rel(os.path.join(out_root, "arms_summary.md")))
    return arms


def cmd_train(a):
    """`train` 子命令：前置校验参数、顺序执行各输入臂（单臂失败不阻断其余臂）并生成 `arms_summary.{md,json}` 与 `done.json`。"""
    try:
        a.text = DS.norm_text(a.text)
    except ValueError as e:
        raise SystemExit(str(e))
    a.seeds = [int(s) for s in a.seeds] or list(SEEDS)
    a.inputs = list(dict.fromkeys(a.inputs))
    if a.name and len(a.inputs) > 1:
        raise SystemExit("--name 只能配一个 --inputs")
    if a.name and a.name in INPUTS and a.name != a.inputs[0]:
        raise SystemExit(f"--name {a.name} 与另一个输入臂的默认目录名重名（inputs={a.inputs[0]}）：换个名字")
    if a.eval_every < 1 or a.log_every < 1:
        raise SystemExit("--eval-every / --log-every 必须 >= 1")
    if a.steps < 0:
        raise SystemExit(f"--steps 必须 >= 0（0 = 按 --epochs 自动算），收到 {a.steps}")
    if a.score_bs <= 0:
        raise SystemExit(f"--score-bs 必须 > 0，收到 {a.score_bs}")
    id_fields_of(a)                                                # 参数校验都放在建目录之前：失败不留半截 run
    for k in (a.name, a.tag):
        if k and not re.fullmatch(r"[A-Za-z0-9_.+-]+", k):
            raise SystemExit("--name / --tag 只能用字母、数字和 _ . - +")
    out_root = os.path.abspath(a.out or os.path.join(OUT_ROOT, time.strftime("%Y%m%d_%H%M%S") + "_ctr_v5"))
    base = os.path.basename(out_root)
    if out_root.startswith(OUT_ROOT + os.sep) and base.count(os.sep) == 0 and not RUN_PAT.match(base):
        raise SystemExit(f"tmp/output 下的目录名要符合 YYYYMMDD_HHMMSS_任务名：{base}")
    os.makedirs(out_root, exist_ok=True)
    cfg = getattr(a, "_train_cfg", None)
    if cfg:
        with open(os.path.join(out_root, "config_resolved.yaml"), "w", encoding="utf-8") as f:
            f.write(resolved_config_yaml(cfg, a))
    log = Logger(os.path.join(out_root, "run.log"))
    t0 = time.time()
    try:
        log(f"train_v5 → {rel(out_root)}；inputs={a.inputs} text={a.text} pair_type={a.pair_type} seeds={a.seeds}")
        # 分几次跑进同一个 --out（比如三臂分三张卡）：根 settings.json 里留着之前几次的 arms，arms_summary 才汇总得全
        sp = os.path.join(out_root, "settings.json")
        try:
            prev = read_json(sp) if os.path.isfile(sp) else {}
        except (OSError, ValueError):
            prev = {}
        if not isinstance(prev, dict) or not isinstance(prev.get("arms"), dict):
            prev = {"arms": {}}
        inv = {"started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "inputs": list(a.inputs), "text": a.text,
               "pair_type": a.pair_type, "seeds": list(a.seeds),
               "args": {k: (rel(v) if isinstance(v, str) and v.startswith(DS.REPO) else v) for k, v in vars(a).items()}}
        run_settings = {"task": "CTR RM v5", "spec": "shared_context/code_dev/20261208_1715_ctr_v5_model.md",
                        "started_at": inv["started_at"], "arms": prev["arms"], "arms_failed": list(prev.get("arms_failed") or []),
                        "invocations": [*(prev.get("invocations") or []), inv], "args": inv["args"],
                        "split_dir": rel(a.split_dir), "data_dir": rel(a.data_dir)}
        dump_json(sp, run_settings)
        # 根 settings.json 的 arms / arms_failed / done.json 的 arms 都按「模型目录名」记（与 arms_summary 同一套键）：
        # 同一个输入臂的消融（--tag / --name / --pair-type）跑进同一份 --out 时各占一项，不会互相覆盖
        failed = set(run_settings["arms_failed"])
        names = [model_name(a, i) for i in a.inputs]
        for inputs, name in zip(a.inputs, names):
            try:
                run_arm(a, inputs, out_root, run_settings, log)
            except Exception as e:  # noqa: BLE001  一个臂失败不拖累其余臂：记下来，最后以非零码退出
                traceback.print_exc()
                log(f"!!!! {name}（inputs={inputs}）失败：{type(e).__name__}: {e}")
                failed.add(name)
            else:
                failed.discard(name)
            run_settings["arms_failed"] = sorted(failed)
            dump_json(sp, run_settings)
        run_settings["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        run_settings["elapsed_s"] = round(time.time() - t0, 1)
        dump_json(sp, run_settings)
        write_arms_summary(out_root, log, expected_seeds=a.seeds)
        has_ok_arms = bool(set(run_settings["arms"]) - failed)
        dump_json(os.path.join(out_root, "done.json"), {
            "status": ("partial" if has_ok_arms else "failed") if failed else "done",
            "arms": sorted(run_settings["arms"]), "arms_failed": sorted(failed), "finished_at": run_settings["finished_at"]})
        this_failed = failed & set(names)                 # 退出码只看这次点名的模型；别的模型之前失败过只体现在 done.json
        log(f"结束 {time.time() - t0:.0f}s：本次完成 {sorted(set(names) - this_failed)}，失败 {sorted(this_failed)}"
            + (f"；这份 --out 里还有之前失败的 {sorted(failed - set(names))}（重跑成功才清掉）" if failed - set(names) else "")
            + f" → {rel(out_root)}")
    finally:
        log.close()
    if this_failed:
        raise SystemExit(f"失败的模型：{sorted(this_failed)}（其余已完成 → {rel(out_root)}）")


# ------------------------------------------------------------------ struct：结构 / 参数量表
def cmd_struct(a):
    """`struct` 子命令：免加载 torch 与大模型权重，打印/导出三输入臂 × 文本路径的分支维度与参数量对照表。"""
    texts = [DS.norm_text(t) for t in a.text] or list(TEXT_MODES)
    out = {"split_dir": rel(a.split_dir), "id_cards": None, "configs": {}}
    D = DS.V5Data(data_dir=a.data_dir, split_dir=a.split_dir, inputs="both", text="A+B", id_fields=id_fields_of(a),
                  id_min_freq=a.id_min_freq, max_tokens=a.max_tokens, workers=a.workers, features=False,
                  vision_encoder=getattr(a, "vision_encoder", "siglip384"),
                  vision_mode=getattr(a, "vision_mode", "dual"),
                  modality_dropout=float(getattr(a, "modality_dropout", 0.0)),
                  plan_xattn=bool(getattr(a, "plan_xattn", False)), gate=bool(getattr(a, "gate", False)),
                  text_encoder=getattr(a, "text_encoder", "clip"))
    D.paths.update({k: v for k, v in feature_paths(a).items() if v})       # --tokens-npz 等覆盖
    notes = []
    for sc, what in ((True, "路径 C 的 token 词表"), (False, "路径 A 的 frozen table")):
        try:                                    # C 只要 token 缓存；A 只要本地 safetensors 的头（都不读表权重）
            D.load_token_info(a.tok_min_freq, a.qwen_dir, scratch=sc)
        except (FileNotFoundError, KeyError, OSError, ValueError) as e:
            notes.append(f"{what}读不到（{type(e).__name__}: {e}），对应规模按未知算")
    print("id 词表（只统计 train pair 引用到的 unit）" + ("".join(f"\n  ※ {n}" for n in notes)))
    out["id_cards"], out["id_dims"] = D.cards, D.dims
    for f in D.id_fields:
        c = D.cards[f]
        print(f"  {f:24s} card {c:>7,}  d {D.dims[f]:>2}  params {(c + 1) * D.dims[f]:>10,}")
    tok = (f"；tok_vocab(C) {D.tok_vocab:,}；frozen table(A) {D.tok_source.get('shape')} {D.tok_source.get('dtype')}"
           if D.stats.get("tokens") else "")
    print("  pair: " + " / ".join(f"{s} {D.pairs[s].summary()['n_pairs']:,}" for s in D.pairs) + tok)
    out["tok_vocab"], out["frozen_table"] = D.tok_vocab, D.tok_source.get("shape")
    for inputs in a.inputs:
        for text in texts:
            use_ocr = (inputs == "both" and getattr(a, "ocr", "off") == "on")
            cfg = dataclasses.replace(D.config(inputs, text, ocr=use_ocr), dropout=a.dropout,
                                      vision_dropout=float(getattr(a, "vision_dropout", 0.05)),
                                      attn_dropout=float(getattr(a, "attn_dropout", 0.10)),
                                      drop_path=float(getattr(a, "drop_path", 0.10)))
            rows, summ = DS.structure_table(cfg)
            out["configs"][f"{inputs}|{text}"] = {"inputs": inputs, "text": text, "ocr": use_ocr, "rows": rows, "summary": summ}
            print(f"\n## inputs={inputs} text={text}：可训参数 {summ['n_params_trainable']:,}"
                  f"（id_emb {summ['n_params_id_emb']:,} / tok_emb {summ['n_params_tok_emb']:,}）fused {summ['fused_dim']}"
                  + (f"；frozen table {summ['n_frozen_values']:,} 值" if summ["n_frozen_values"] else ""))
            print("| branch | name | type | card | rows | in | out | params |\n|---|---|---|---:|---:|---:|---:|---:|")
            for r in rows:
                print("| {branch} | {name} | {type} | {card} | {rows} | {in} | {out} | {params} |".format(
                    **{k: ("" if r.get(k) is None else (f"{r[k]:,}" if isinstance(r[k], int) and not isinstance(r[k], bool) else r[k]))
                       for k in ("branch", "name", "type", "card", "rows", "in", "out", "params")}))
    if a.json:
        dump_json(a.json, out)
        print(f"\n→ {a.json}")


# ------------------------------------------------------------------ score：从 ckpt 重新打分
def cmd_score(a):
    """`score` 子命令：加载一个或多个 `ckpt.pt`，校验数据指纹与词表一致后按 `score_splits` 复现打分并可选重跑 harness。"""
    if len(a.ckpt) > 1:
        out_dirs = [os.path.abspath(a.out_dir or os.path.dirname(os.path.abspath(p))) for p in a.ckpt]
        if len(set(out_dirs)) < len(out_dirs):
            raise ValueError("多个 ckpt 不能共用同一个输出目录（会互相覆盖）；必须为每个 ckpt 指定独立输出目录或省略 --out-dir")
    torch = DS._torch()
    M = _model()
    dev = setup_torch(a)
    for ck_path in a.ckpt:
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        cfg = DS.V5Config.from_dict(ck["config"])
        src = ck.get("source") or {}
        data_dir = a.data_dir or src.get("data_dir") or DS.DATA
        split_dir = a.split_dir or src.get("split_dir") or DS.SPLIT_DIR
        qwen_dir = a.qwen_dir or src.get("qwen_dir")
        paths = dict(src.get("paths") or DS.default_paths(data_dir, cfg.vision_encoder, cfg.text_encoder))
        for key in ("vision", "plan", "ocr", "title", "tokens", "ocr_mask"):
            v = getattr(a, key + "_npz", None)
            if v:
                paths[key] = v
        for key, attr in (("plan_dir", "plan_dir_path"), ("ocr_lines", "ocr_lines_path")):
            v = getattr(a, attr, None)
            if v:
                paths[key] = v
        da = {"id_min_freq": a.id_min_freq, "tok_min_freq": a.tok_min_freq, "max_tokens": a.max_tokens,
              "max_n": DS.MAX_IMAGES}
        da.update((ck.get("extra") or {}).get("data_args") or {})     # 以训练时的词表参数为准（ckpt 里存了一份）
        D = DS.V5Data(data_dir=data_dir, split_dir=split_dir, inputs=cfg.inputs, text=cfg.text, id_fields=tuple(cfg.id_fields),
                      id_min_freq=da["id_min_freq"], tok_min_freq=da["tok_min_freq"], max_tokens=da["max_tokens"],
                      max_n=da["max_n"], paths=paths, qwen_dir=qwen_dir, workers=a.workers, ocr=cfg.ocr,
                      vision_encoder=cfg.vision_encoder, vision_mode=cfg.vision_mode,
                      text_encoder=cfg.text_encoder)
        verify_fingerprints(ck.get("fingerprints"), data_fingerprints(D), what=f"score({rel(ck_path)})")
        D.to(dev)
        model = M.CTRRewardModelV5(cfg, tok_table=D.tok_table)
        model.load_state_dict(ck["model"], strict=True)
        model = model.to(dev).eval()
        check_vocab(D, ck, print)
        out_dir = a.out_dir or os.path.dirname(os.path.abspath(ck_path))
        os.makedirs(out_dir, exist_ok=True)
        for stale in ("eval_v5.json", "eval_v5_report.md"):
            sp_file = os.path.join(out_dir, stale)
            if os.path.isfile(sp_file):
                os.remove(sp_file)
        print(f"{rel(ck_path)}: inputs={cfg.inputs} text={cfg.text} ocr={cfg.ocr} step={ck.get('step')} seed={ck.get('seed')}"
              f" → {rel(out_dir)}")
        scored = score_splits(D, model, a.score_bs, a.split)          # 与训练落盘同一套打分 → 逐位可复现
        score_files = []
        met_path = os.path.join(out_dir, "metrics.json")
        met = read_json(met_path) if os.path.isfile(met_path) else {}
        met.update({
            "seed": ck.get("seed", met.get("seed", 0)),
            "inputs": cfg.inputs,
            "text": cfg.text,
            "ocr": bool(cfg.ocr),
            "text_encoder": cfg.text_encoder,
            "steps": ck.get("n_steps", met.get("steps")),
            "rescored_from": rel(ck_path),
            "rescored_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        for sp in a.split:
            units, s = scored[sp]
            path = os.path.join(out_dir, f"scores_{sp}.npz")
            DS.save_scores(path, units, s)
            score_files.append(path)
            sc = np.full(D.units.n, np.nan, np.float64)
            sc[units] = s
            met[sp] = J(DS.metric_aucs(D.pairs[sp], np.arange(len(D.pairs[sp])), sc, None if sp == "train" else D.train_urls))
            again = auc_from_file(D, sp, path)
            met[sp]["from_file"] = {k: again[k] for k in again if k.endswith("_auc")}
            print(f"{rel(ck_path)} {sp}: {len(units):,} unit → {path}")
        if a.eval_harness != "off" and "val" in a.split and "test" in a.split:
            seed_val = int(met["seed"]) if met.get("seed") is not None else 0
            in_seed_dir = os.path.basename(os.path.abspath(out_dir)) == f"seed{seed_val}"
            exp_seeds = [seed_val] if in_seed_dir else None
            res_h, status = run_harness(split_dir, score_files, a, out_dir, print, expected_seeds=exp_seeds)
            h_seed = seed_val if in_seed_dir else (
                (res_h.get("meta") or {}).get("seeds", [seed_val])[0] if res_h else seed_val
            )
            attach_harness(res_h, status, h_seed, met, print)
            dump_json(met_path, met)
            if status != "ok" or not res_h or met["harness"].get("cross_check") != "ok":
                raise RuntimeError(f"score harness 校验失败（status={status}）")
        else:
            met["harness"] = {"status": "off" if a.eval_harness == "off" else "stale_removed",
                              "has_ci": False}
            dump_json(met_path, met)


def check_vocab(D, ck, log):
    """ckpt 里的 id 词表 / 路径 C 重映射表必须与当前数据重建的一致（切分、min-freq 变了就不能复用这个 ckpt）。"""
    v = ck.get("id_vocab")
    if v is not None and {f: dict(m) for f, m in v.items()} != {f: dict(m) for f, m in D.vocab.items()}:
        raise ValueError("ckpt 里的 id 词表与当前数据重建的不一致（切分或 --id-min-freq 变了？）")
    tr = ck.get("tok_remap")
    if tr is not None:
        tr = tr.numpy() if hasattr(tr, "numpy") else np.asarray(tr)
        if D.tok_remap is None or len(tr) != len(D.tok_remap) or bool((tr != D.tok_remap).any()):
            raise ValueError("ckpt 里的 token 重映射表（路径 C）与当前数据重建的不一致（token 缓存或 --tok-min-freq 变了？）")


# ------------------------------------------------------------------ prepare：token 缓存
def cmd_prepare(a, tok=None):
    """tok 可注入（单测用假 tokenizer）；缺省读本地 Qwen3-VL tokenizer。"""
    log = print
    out = a.out or DS.default_paths(a.data_dir)["tokens"]
    if os.path.isfile(out) and not a.force:
        print(f"已存在 {out}（重建加 --force）")
        return
    p = feature_paths(a)
    units = DS.load_units(a.data_dir, (), a.workers)
    awemes = sorted(set(units.aweme))
    DS.build_token_cache(out, awemes, p["plan_dir"], p["ocr_lines"], a.qwen_dir, a.max_tokens, a.workers, log, tok=tok)


# ------------------------------------------------------------------ CLI
def add_common(p, data_dir=DS.DATA, split_dir=DS.SPLIT_DIR, split=False, features=False):
    """向子命令解析器注册共用数据目录、Qwen 目录、线程数及可选特征路径覆写参数。"""
    p.add_argument("--data-dir", default=data_dir)
    if split:
        p.add_argument("--split-dir", default=split_dir)
    p.add_argument("--qwen-dir", default=None, help="本地 Qwen3-VL 权重目录（默认自动找；不联网）")
    p.add_argument("--max-tokens", type=int, default=DS.MAX_TOKENS)
    p.add_argument("--workers", type=int, default=16, help="大文件并行读的线程数")
    if features:
        for key in ("vision", "plan", "ocr", "title", "tokens", "ocr_mask"):
            p.add_argument(f"--{key.replace('_', '-')}-npz", dest=f"{key}_npz", default=None,
                           help=f"覆盖 {key} 特征文件路径" + ("（siglip384 文本底座的 OCR mask 校验用）" if key == "ocr_mask" else ""))
        p.add_argument("--plan-dir", dest="plan_dir_path", default=None)
        p.add_argument("--ocr-lines", dest="ocr_lines_path", default=None)


def add_vocab_args(p):
    """id / token 词表参数（train、struct、score 共用）。"""
    p.add_argument("--id-min-freq", type=int, default=1,
                   help="id 取值在 train_units（去重 train unit）中至少出现的 unit 数（per-unit document frequency），低于它 → 默认向量")
    p.add_argument("--tok-min-freq", type=int, default=5, help="路径 C 的 token 词表最小频次（训练集内）")
    p.add_argument("--drop-id-fields", nargs="*", default=[], help="不进模型的 id 字段（消融，如 creative_id aweme）")


def add_vision_args(p):
    """视觉底座 / 读出结构参数（train、struct 共用；默认即图像侧定案）。"""
    g = p.add_argument_group("视觉底座 / 读出结构")
    g.add_argument("--vision-encoder", choices=DS.VISION_ENCODERS + ("auto",), default="siglip384",
                   help="视觉底座：siglip384（默认，1152 维 pooled）/ clipL14（旧基线，768 维）；"
                        "auto = 跟随 --vision-npz 的实际宽度（合成 / 自定义特征用，不做 768/1152 校验）")
    g.add_argument("--vision-mode", choices=DS.VISION_MODES, default="dual",
                   help="视觉读出：dual（默认定案结构）/ pool（改动前 SeqBranch，逐位回退）")
    g.add_argument("--vision-dropout", type=float, default=0.05, help="dual 分支输入 dropout（pool 不读）")
    g.add_argument("--attn-dropout", type=float, default=0.10, help="dual 分支注意力 dropout（pool 不读）")
    g.add_argument("--drop-path", type=float, default=0.10, help="dual 分支残差 DropPath（pool 不读）")


def add_text_args(p):
    """文本底座开关（B 路径 plan / OCR / title；train、struct 共用，默认 = 现役 CLIP）。"""
    g = p.add_argument_group("文本底座（B 路径 plan / OCR / title）")
    g.add_argument("--text-encoder", choices=DS.TEXT_ENCODERS + ("auto",), default="clip",
                   help="clip（默认，现役：plan CLIP-B/32 512 / OCR·title CLIP-L/14 768）/ "
                        "siglip384（SigLIP-so400m-384 文本塔，三路统一 1152 维，与视觉同空间）/ "
                        "auto = 跟随 --{plan,ocr,title}-npz 的实际宽度（合成 / 自定义特征用，不做底座校验）")


def add_fusion_args(p):
    """融合结构开关（both 臂）：模态 dropout / plan→视觉 cross-attn / 分支门控，默认全关。

    全关时不构造任何新参数、不消耗额外 RNG，默认路径与改动前逐位一致（逐位一致性门禁）。
    YAML 里写 `modality_dropout: 0.15` / `plan_xattn: true` / `gate: true` 走同一组键。
    """
    g = p.add_argument_group("融合结构（both 臂；默认全关 = 现役 concat 融合）")
    g.add_argument("--modality-dropout", type=float, default=0.0,
                   help="训练期每样本丢 plan / vision 之一整块表示的概率 p ∈ [0, 0.5]：p = 每个模态各自的"
                        "丢弃概率（P(全留) = 1-2p，两个永不同时丢）；0 = 关，eval 恒关")
    g.add_argument("--plan-xattn", action="store_true",
                   help="plan 句子槽位作 query、视觉图 token 作 key/value 的 1 层 4 头 cross-attn（需要 vision-mode dual）")
    g.add_argument("--gate", action="store_true", help="concat 前每个分支乘可学标量门 2·sigmoid(a)，a 初始 0 → 1.0")


def add_struct_args(p):
    """向 `struct` 子命令注册输入臂、文本路径、dropout、词表与 JSON 导出参数。"""
    p.add_argument("--inputs", nargs="+", choices=INPUTS, default=list(INPUTS))
    p.add_argument("--text", nargs="+", default=[], help="文本开关（默认全列：A+B / A / B / C+B / C）")
    p.add_argument("--dropout", type=float, default=0.3)
    add_vocab_args(p)
    p.add_argument("--json", default="", help="把表另存成 json")


def add_device_args(p):
    """向 `train`/`score` 子命令注册设备、CPU 线程数、TF32 与确定性算子开关。"""
    p.add_argument("--device", default="cuda", help="cuda / cuda:N（默认）；cpu 必须同时给 --allow-cpu")
    p.add_argument("--allow-cpu", action="store_true",
                   help="显式允许 CPU（仅限单测 / ≤20 步合成 smoke）；会打印 [WARN] 使用 CPU 训练")
    p.add_argument("--threads", type=int, default=8, help="CPU 线程数（devbox 配额 8 核）")
    p.add_argument("--no-tf32", action="store_true", help="关 TF32（默认 cuda 上开；--deterministic 开启时也会强制关 TF32）")
    p.add_argument("--deterministic", dest="deterministic", action="store_true", default=True,
                   help="开启确定性算子与关 TF32（默认开启；CUDA 上部分算子或跨硬件仍可能有极小差异）")
    p.add_argument("--no-deterministic", dest="deterministic", action="store_false",
                   help="关闭确定性算子以追求吞吐")


def build_parser():
    """构建顶层 `argparse.ArgumentParser` 及 `prepare` / `struct` / `train` / `score` 四个子命令解析器。"""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="", help="训练配置：code/reward/ctr/config/<模型名>_<配置名>.yaml；命令行上另给的参数覆盖它")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="离线 tokenize：plan + OCR → token id 缓存 npz")
    add_common(p)
    p.add_argument("--out", default=None, help="输出 npz（默认 feature/20261208_ctr_v5_text_tokens/qwen3vl_tokens.npz）")
    p.add_argument("--plan-dir", dest="plan_dir_path", default=None)
    p.add_argument("--ocr-lines", dest="ocr_lines_path", default=None)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("struct", help="打印 / 导出结构与参数量表（不建模型、不读表权重）")
    add_common(p, split=True)
    p.add_argument("--tokens-npz", default=None, help="token 缓存路径（默认 feature/20261208_ctr_v5_text_tokens/qwen3vl_tokens.npz）")
    # struct 不读特征（features=False），但 `--vision-encoder auto` 要按 npz 的实际宽度出表；
    # 自定义特征必须能指到真实文件，否则 auto 只能报错（P1-5）。其余 plan/ocr/title 不影响结构宽度，不开放。
    p.add_argument("--vision-npz", default=None, help="覆盖视觉特征路径（配合 --vision-encoder auto 从文件解析宽度）")
    p.add_argument("--ocr", choices=("on", "off"), default="off", help="both 臂是否启用 OCR 分支（默认 off）")
    add_vision_args(p)
    add_text_args(p)
    add_fusion_args(p)
    add_struct_args(p)

    p = sub.add_parser("train", help="训练 + val 选模 + 打分 + eval_harness_v5")
    add_common(p, split=True, features=True)
    add_vocab_args(p)
    add_device_args(p)
    g = p.add_argument_group("输入臂 / 文本路径")
    p.add_argument("--inputs", nargs="+", choices=INPUTS, default=["both"], help="输入臂（spec §6；可给多个，顺序各训一遍）")
    p.add_argument("--text", default="A+B", help="文本路径：A+B / A / B / C+B / C（默认 A+B）")
    p.add_argument("--ocr", choices=("on", "off"), default="off", help="both 臂是否启用 OCR 分支（默认 off；img/plan 臂忽略）")
    add_vision_args(p)
    add_text_args(p)
    add_fusion_args(p)
    g = p.add_argument_group("训练（spec §3.4）")
    g.add_argument("--pair-type", choices=("inter", "both"), default="both", help="both = inter:cross 1:1")
    g.add_argument("--alpha", type=float, default=0.5, help="isq 权重指数：w ∝ 1/n_campaign^alpha")
    g.add_argument("--batch", type=int, default=128)
    g.add_argument("--lr", type=float, default=1e-4)
    g.add_argument("--wd", type=float, default=0.1)
    g.add_argument("--dropout", type=float, default=0.3)
    g.add_argument("--clip", type=float, default=5.0)
    g.add_argument("--epochs", type=float, default=2.0, help="steps ≈ epochs × ctr20 pair 数 / batch")
    g.add_argument("--steps", type=int, default=0, help=">0 时覆盖 epochs 算出的步数")
    g.add_argument("--warmup", type=float, default=0.05)
    g.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    g = p.add_argument_group("监控 / 选模")
    g.add_argument("--eval-every", type=int, default=200, help="每多少步算 train 采样 AUC + val AUC（最后一步必算）")
    g.add_argument("--log-every", type=int, default=100, help="每多少步写一条 loss 记录")
    g.add_argument("--train-eval-pairs", type=int, default=20000, help="train 采样 AUC 的 pair 数（0 = 全量）")
    g = p.add_argument_group("特征 / 词表")
    p.add_argument("--id-init-std", type=float, default=0.0, help="id embedding 初始化 std（0 = 全零起步）")
    p.add_argument("--missing-pad-zero", action="store_true",
                   help="字面按 spec 用 padding_idx=0：缺失 / 未知默认向量恒零、不可学（默认它可学）")
    p.add_argument("--max-n", type=int, default=DS.MAX_IMAGES, help="每个 aweme 最多几张图的序列特征")
    g = p.add_argument_group("产物 / harness")
    g.add_argument("--train-scores", dest="train_scores", action="store_true", default=True,
                   help="同时写 scores_train.npz（harness 里多一行 in-sample 的 train inter/cross AUC）")
    g.add_argument("--no-train-scores", dest="train_scores", action="store_false", help="不写 scores_train.npz")
    g.add_argument("--score-bs", type=int, default=512, help="打分时的 unit batch")
    g.add_argument("--out", default="", help="run 根目录（默认 tmp/output/<ts>_ctr_v5/）")
    g.add_argument("--name", default="", help="模型目录名（默认 = 臂名；只配单个 --inputs）")
    g.add_argument("--tag", default="", help="模型目录名后缀（消融用）")
    g.add_argument("--eval-harness", choices=("import", "subprocess", "off"), default="import",
                   help="训练完怎么调 eval_harness_v5：同进程 import / 子进程 / 不调")
    g.add_argument("--eval-B", type=int, default=2000, help="bootstrap 次数（0 = 只算点估计、不给 CI）")
    g.add_argument("--eval-seed", type=int, default=0, help="bootstrap 随机种子")
    g.add_argument("--eval-cluster", choices=("dyadic", "two_way", "url_a", "urlpair"), default="dyadic")
    g.add_argument("--redo", action="store_true", help="已有 done.json 的 seed 也重训（默认跳过）")
    g.add_argument("--state-every", type=int, default=0,
                   help="每 N 步原子写 trainer_state.pt（0 = 跟 --eval-every 一致）")
    g.add_argument("--resume", default="",
                   help="auto = seed 目录有 trainer_state.pt 就续；也可给显式 .pt 路径；空 = 从头开始")

    p = sub.add_parser("score", help="从 ckpt 重新打分（不训练；词表 / 开关 / 来源按 ckpt 里存的复原并校验）")
    add_common(p, data_dir=None, split_dir=None, split=True, features=True)
    add_device_args(p)
    p.add_argument("--ckpt", nargs="+", required=True, help="一个或多个 ckpt.pt")
    p.add_argument("--split", nargs="+", choices=SPLITS, default=["val", "test"])
    add_vocab_args(p)
    p.add_argument("--score-bs", type=int, default=512)
    p.add_argument("--out-dir", default="", help="默认写回各自 ckpt 所在目录")
    p.add_argument("--eval-harness", choices=("import", "subprocess", "off"), default="import",
                   help="重打分后重算 eval_harness_v5（默认 import；off 时删旧 eval_v5.*）")
    p.add_argument("--eval-B", type=int, default=2000)
    p.add_argument("--eval-seed", type=int, default=0)
    p.add_argument("--eval-cluster", choices=("dyadic", "two_way", "url_a", "urlpair"), default="dyadic")
    return ap


def main(argv=None):
    """CLI 主入口：先合并 `--config` YAML 默认值再按命令行覆盖，最后分发至对应子命令处理函数。"""
    ap = build_parser()
    sub_parsers = []
    for act in ap._actions:
        if isinstance(act, argparse._SubParsersAction):
            sub_parsers.extend(act.choices.values())
    pre = ap.parse_known_args(argv)[0]
    cfg = load_train_config(pre.config) if pre.config else {}
    apply_config(cfg, ap, *sub_parsers, source=pre.config)
    a = ap.parse_args(argv)
    a._train_cfg = cfg
    {"prepare": cmd_prepare, "struct": cmd_struct, "train": cmd_train, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
