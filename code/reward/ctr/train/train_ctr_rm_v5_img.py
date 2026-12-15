#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CTR RM v5 图像侧变体训练 CLI（新增文件，不改 `train_ctr_rm_v5.py`）。

核心作用：
  用**同一套**训练循环（`trainer/ctr_rm_trainer.Trainer`）、同一套数据 / 评测工具
  （`train_ctr_rm_v5` 的 `make_train_fn / make_val_fn / score_splits / build_seed_manifest / run_harness ...`）
  训练 `model/ctr_rm_v5_img.py` 的视觉结构。**默认 = 定案结构**：`--encoder siglip384 --vision-mode dual`
  （SigLIP pooled + 无位置编码双路读出 + 张数通道，不带 patch）；其余模式（pool / pool_cnt / pool_big /
  v1 系 / v2 / v3 / patchcat）保留为 experimental 对照。
  本文件只做「接线 + 产物落盘」，不复制训练循环（循环只存在于 `Trainer.train()`）。

输入：
  - 数据：`data/dataset_v5_img.ImgV5Data`（父类 `V5Data` + SigLIP / Qwen3-VL pooled / patch 扩展）；
  - 超参：与 `train_ctr_rm_v5.py train` 同名同义（pair-type / alpha / batch / lr / wd / dropout / steps / ...）；
  - 新增开关：`--vision-mode {dual,pool,pool_cnt,pool_big,v1,v1_nocnt,v1_nopos,v1_flat,v2,v3,patchcat}`
    （默认 `dual`）、`--encoder {siglip384,clipL14,qwen3vlemb2b}`（默认 `siglip384`）、
    `--config <yaml>`（先读 yaml 当默认值，命令行仍可覆盖；定案配置见
    `model/ctr_rm_v5_img_siglip_dual.yaml`）、
    `--vision-dropout 0.05`、`--patch-dropout 0.15`、`--query-dropout 0.10`、`--attn-dropout 0.10`、
    `--drop-path 0.10`、`--gpu 0`（进程内 `torch.cuda.set_device`，配合外层 `CUDA_VISIBLE_DEVICES`）；
  - `--parity`：同 seed、同 30 步跑「父类模型」与「vision_mode=pool 的变体」，逐字段对比 `val_log.jsonl` 第一行。

输出（默认 `--out tmp/code_dev/20261211_imgfeat/runs/<model_tag>/`）：
  - `<model_dir>/settings.json`、`<model_dir>/train.log`；
  - `<model_dir>/seed<k>/{ckpt.pt, train_log.jsonl, val_log.jsonl, metrics.json, done.json, scores_{val,test}.npz}`；
  - `--parity` 时：`<out>/parity/{parent,pool}/seed<k>/...` + `<out>/parity_report.json`。

验收口径（与 v5 完全一致，不改）：
  - 选模只看 val `inter_auc`（严格更优才换 ckpt）；
  - 筛选阶段 `--eval-harness off`；3 seed 确认时才开 `--eval-harness import` 算 bootstrap CI；
  - `--vision-mode pool --encoder clipL14` 与 v5 主线同 seed 30 步的 val_log 首行逐字段相同（`--parity` 自检）。

跑法（GPU worker；4 卡并行见 `tmp/code_dev/20261211_imgfeat/run_variants.sh`）：
  # 定案生产配置（yaml 给默认值，命令行覆盖 seed / gpu / out）
  python3 code/reward/ctr/train/train_ctr_rm_v5_img.py --config code/reward/ctr/model/ctr_rm_v5_img_siglip_dual.yaml \
      --seeds 42 --device cuda --gpu 0 --out tmp/code_dev/20261211_imgfeat/runs/dual_s42
  # 等价的最小白名单（不写 encoder / vision-mode 时就是定案结构）
  python3 code/reward/ctr/train/train_ctr_rm_v5_img.py --inputs both --text A+B --steps 200 \
      --device cuda --gpu 0 --eval-harness off
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import gc
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CTR_ROOT = os.path.dirname(HERE)
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from code.reward.ctr.data import dataset_v5 as DS  # noqa: E402
from code.reward.ctr.data.dataset_v5 import INPUTS  # noqa: E402
from code.reward.ctr.data.dataset_v5_img import ENCODERS, VISION_MODES, ImgV5Data, img_paths  # noqa: E402
from code.reward.ctr.model import ctr_rm_v5 as M  # noqa: E402
from code.reward.ctr.model import ctr_rm_v5_img as IMG  # noqa: E402
from code.reward.ctr.train import train_ctr_rm_v5 as TV  # noqa: E402
from code.reward.ctr.trainer.ctr_rm_trainer import resolve_resume  # noqa: E402

IMG_CODE_FILES = ("model/ctr_rm_v5_img.py", "data/dataset_v5_img.py", "train/train_ctr_rm_v5_img.py")
DEFAULT_OUT = os.path.join(DS.REPO, "tmp/code_dev/20261211_imgfeat/runs")


# ------------------------------------------------------------------ 小工具
def img_code_md5():
    """新增 3 个文件的 md5（并进 seed manifest 的 extra，改代码触发重训）。"""
    return {f: TV._md5_file(os.path.join(CTR_ROOT, f)) for f in IMG_CODE_FILES}


def model_tag(a):
    """模型目录 / 产物 tag：`img_<mode>_d05_<clip|siglip|qwen>`（可用 `--name` 整体覆盖）。"""
    if a.name:
        return a.name
    enc = {"clipL14": "clip", "siglip384": "siglip", "qwen3vlemb2b": "qwen"}[a.encoder]
    return f"img_{a.vision_mode}_d{int(round(float(a.vision_dropout) * 100)):02d}_{enc}"


def build_img_data(a, inputs, text, log):
    """构造 `ImgV5Data`（特征路径复用 `TV.feature_paths`，再补 pooled / patch 覆盖）。"""
    use_ocr = (a.inputs_ocr and inputs == "both")
    paths = TV.feature_paths(a)
    p = img_paths(a.data_dir, a.encoder)
    paths["vision_siglip"] = p["vision_siglip"]
    paths["vision_qwen"] = p["vision_qwen"]
    paths["patch"] = p["patch"]
    if getattr(a, "vision_siglip_npz", None):
        paths["vision_siglip"] = a.vision_siglip_npz
    if getattr(a, "vision_qwen_npz", None):
        paths["vision_qwen"] = a.vision_qwen_npz
    if getattr(a, "patch_npz", None):
        paths["patch"] = a.patch_npz
    return ImgV5Data(data_dir=a.data_dir, split_dir=a.split_dir, inputs=inputs, text=text,
                     id_fields=tuple(TV.id_fields_of(a)), id_min_freq=a.id_min_freq, tok_min_freq=a.tok_min_freq,
                     max_tokens=a.max_tokens, max_n=a.max_n, paths=paths, qwen_dir=a.qwen_dir, workers=a.workers,
                     features=True, log=log, ocr=use_ocr,
                     encoder=a.encoder, vision_mode=a.vision_mode,
                     vision_path=getattr(a, "vision_path", None), patch_path=getattr(a, "patch_npz", None),
                     patch_bulk=bool(getattr(a, "patch_bulk", False)),
                     patch_nimg=int(getattr(a, "patch_nimg", 4) or 4),
                     vision_dropout=a.vision_dropout, attn_dropout=a.attn_dropout,
                     patch_dropout=a.patch_dropout, query_dropout=a.query_dropout, drop_path=a.drop_path)


def extra_meta(D, a):
    """并进 manifest 与 ckpt 的附加信息（新代码指纹 / patch 配置 / 正则项）。

    patch 只取**静态**字段：`n_gathered/n_absent` 是运行计数，放进 manifest 会让每个 seed 的指纹不同、
    断点续训永远判定失效（踩过一次）。
    """
    ps = D.patch_stats()
    static = {k: ps.get(k) for k in ("enabled", "path", "present", "mode", "cache_size", "reason", "patch_nimg")}
    return {"img_code_md5": img_code_md5(), "vision_mode": a.vision_mode, "encoder": a.encoder,
            "regularizers": {"vision_dropout": a.vision_dropout, "attn_dropout": a.attn_dropout,
                             "patch_dropout": a.patch_dropout, "query_dropout": a.query_dropout,
                             "drop_path": a.drop_path},
            "patch": static,
            # patch npz 不在父类 data_fingerprints 里，单独记指纹（换了 patch 特征必须触发重训）
            "patch_file": TV.file_fingerprint(static.get("path")) if static.get("enabled") else None}


def _done_ok(out_dir, manifest, seed, steps):
    p = os.path.join(out_dir, "done.json")
    if not os.path.isfile(p):
        return False
    try:
        dn = TV.read_json(p)
    except (OSError, ValueError):
        return False
    return (dn.get("status") == "done" and dn.get("manifest") == manifest
            and int(dn.get("seed", -1)) == int(seed) and int(dn.get("steps", -1)) == int(steps)
            and os.path.isfile(os.path.join(out_dir, "ckpt.pt"))
            and os.path.isfile(os.path.join(out_dir, "metrics.json")))


# ------------------------------------------------------------------ 单 seed
def train_one_img(D, seed, out_dir, hp, a, log=print, extra=None, model_kind="img"):
    """训练一个 seed（循环委托 `Trainer`）：val inter-AUC 选模 → best ckpt → 分数 + metrics + done。

    与 `train_ctr_rm_v5.train_one` 的差别只在两处接线：模型类换成 `CTRRewardModelV5Img`
    （`model_kind="parent"` 时用父类，做 parity 对照），复原 ckpt 用 `load_ckpt_img`。
    """
    torch = DS._torch()
    dev = D.dev
    T = D.pairs["train"]
    os.makedirs(out_dir, exist_ok=True)
    done = os.path.join(out_dir, "done.json")
    mp = os.path.join(out_dir, "metrics.json")

    tr_all = D.ctr20_idx("train", "both")
    tr_use = D.ctr20_idx("train", hp.pair_type)
    steps = int(hp.steps) or DS.plan_steps(T, tr_all, hp.pair_type, hp.batch, hp.epochs)
    if steps <= 0:
        raise ValueError(f"steps 必须 > 0，收到 {steps}")
    man = TV.build_seed_manifest(D, seed, hp, steps, a.train_scores, seeds=a.seeds, extra=extra)
    if not a.redo and _done_ok(out_dir, man, seed, steps):
        log(f"skip {TV.rel(out_dir)}（done.json + manifest 一致；重跑加 --redo）")
        return TV.read_json(mp)
    if os.path.isfile(done):
        os.remove(done)
    t_all = time.time()

    w_np, n_camp = DS.isq_weights(T, tr_use, hp.alpha)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if model_kind == "parent":
        model = M.CTRRewardModelV5(D.cfg, tok_table=D.tok_table).to(dev)
    else:
        model = IMG.CTRRewardModelV5Img(D.cfg, tok_table=D.tok_table, vision_mode=a.vision_mode).to(dev)
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=hp.lr, weight_decay=hp.wd)
    warm = max(1, int(hp.warmup * steps))
    rng = np.random.default_rng(seed)
    stream = DS.PairStream({DS.INTER: tr_use[T.ptype[tr_use] == DS.INTER],
                            DS.CROSS: tr_use[T.ptype[tr_use] == DS.CROSS]}, hp.batch, hp.pair_type, rng)
    w_all = np.zeros(len(T), np.float32)
    w_all[tr_use] = w_np
    t_ua = torch.from_numpy(T.ua).to(dev)
    t_ub = torch.from_numpy(T.ub).to(dev)
    t_y = torch.from_numpy(T.y == 1).to(dev)
    t_w = torch.from_numpy(w_all).to(dev)
    val_fn = TV.make_val_fn(D, a.score_bs)
    train_fn = TV.make_train_fn(D, hp)
    vp = model.vision_params() if hasattr(model, "vision_params") else 0
    log(f"[s{seed}] {a.vision_mode}/{model_kind} 可训参数 {model.n_params:,}（视觉分支 {vp:,}）；"
        f"训练 pair {len(tr_use):,}（{hp.pair_type}），isq 权重 [{w_np.min():.3f}, {w_np.max():.3f}]，"
        f"campaign {int((n_camp > 0).sum()):,}；steps {steps}（warmup {warm}），batch {hp.batch}，device {dev}")
    log("[s%d] 分支：%s" % (seed, " | ".join(f"{k}:{v:,}" for k, v in model.branch_params().items())))

    ckpt = os.path.join(out_dir, "ckpt.pt")
    tr_args = TV.TrainingArguments(
        output_dir=out_dir, per_device_train_batch_size=hp.batch, learning_rate=hp.lr, weight_decay=hp.wd,
        num_train_steps=steps, warmup=hp.warmup, logging_steps=hp.log_every, eval_steps=hp.eval_every,
        save_steps=hp.eval_every, seed=seed, max_grad_norm=hp.clip, score_bs=a.score_bs,
        state_every=int(getattr(a, "state_every", 0) or 0), clean_state=True)
    trainer = TV.Trainer(
        model=model, args=tr_args,
        train_dataset={"D": D, "stream": stream, "t_ua": t_ua, "t_ub": t_ub, "t_y": t_y, "t_w": t_w},
        compute_loss=M.pairwise_bce, optimizer=opt, log_fn=log, val_fn=val_fn, train_fn=train_fn,
        n_train_pairs=len(tr_use), metrics4=TV.METRICS4,
        ckpt_meta={"hp": dataclasses.asdict(hp), "source": TV.data_sources(D),
                   "fingerprints": man["data_fingerprints"], "extra": extra or {}, "seed_man": man,
                   # 这两个键会作为 extra kwarg 进 ckpt：变体复原靠 config.vision_mode + vision_mode
                   "vision_mode": a.vision_mode, "encoder": a.encoder,
                   "vision_stats": D.patch_stats(), "branch_params": model.branch_params()})
    resume_path, resume_why = resolve_resume(getattr(a, "resume", ""), out_dir, redo=bool(a.redo))
    if resume_why:
        log(f"[resume] {resume_why}")
    tr_res = trainer.train(resume_from_checkpoint=resume_path,
                           resume_auto=(getattr(a, "resume", "").strip() == "auto" and not a.redo))
    best_step, best_val, n_eval = tr_res["best_step"], tr_res["best_val_inter_auc"], tr_res["n_eval"]
    train_secs, eval_secs, step_secs = tr_res["train_secs"], tr_res["eval_secs"], tr_res["step_secs"]
    del opt, model, trainer
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # ---- best ckpt → 三个 split 的 unit 并集一遍打完再切（同一 unit 在各文件逐位相同）
    model = IMG.load_ckpt_img(ckpt, tok_table=D.tok_table, device=dev)[0]
    want = ["val", "test"] + (["train"] if a.train_scores else [])
    scored = TV.score_splits(D, model, a.score_bs, want)
    res = {"seed": int(seed), "inputs": D.cfg.inputs, "text": D.cfg.text, "ocr": bool(D.cfg.ocr),
           "vision_mode": a.vision_mode, "encoder": a.encoder,
           "vision": {"params": int(model.vision_params()), "branches": model.branch_params(),
                      "stats": D.patch_stats()},
           "regularizers": extra["regularizers"],
           "pair_type": hp.pair_type, "steps": steps, "batch": hp.batch,
           "select": {"metric": "val_inter_auc", "mode": "max",
                      "rule": "val inter-AUC 严格更优才换 ckpt；并列保留更早的 step",
                      "best_step": best_step, "best_val_inter_auc": best_val, "n_evals": n_eval,
                      "fallback_final": False}}
    for sp in want:
        units, s = scored[sp]
        path = os.path.join(out_dir, f"scores_{sp}.npz")
        DS.save_scores(path, units, s)
        sc = np.full(D.units.n, np.nan, np.float64)
        sc[units] = s
        res[sp] = TV.J(DS.metric_aucs(D.pairs[sp], np.arange(len(D.pairs[sp])), sc,
                                      None if sp == "train" else D.train_urls))
        again = TV.auc_from_file(D, sp, path)
        res[sp]["from_file"] = {k: again[k] for k in again if k.endswith("_auc")}
        if sp == "val":
            res["select"]["val_inter_auc_from_file"] = again.get("inter_auc")
            if best_val is not None and (again.get("inter_auc") is None or abs(again["inter_auc"] - best_val) > 1e-6):
                raise RuntimeError(f"[s{seed}] ckpt 复原后的 val inter-AUC（{again.get('inter_auc')}）"
                                   f"与选模记录（{best_val}）不一致")
    res["n_params_trainable"] = model.n_params
    res["secs"] = {"train": round(train_secs - eval_secs, 1), "eval": round(eval_secs, 1),
                   "total": round(time.time() - t_all, 1), "per_step": round(step_secs / max(1, steps), 4)}
    TV.dump_json(mp, res)
    TV.dump_json(done, {"status": "done", "seed": int(seed), "steps": steps, "best_step": best_step,
                        "best_val_inter_auc": best_val, "manifest": man,
                        "vision_mode": a.vision_mode, "encoder": a.encoder,
                        "vision_params": int(model.vision_params()),
                        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), **res["secs"]})
    del model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    log(f"[s{seed}] best@{best_step}: val " + TV.fauc(res["val"], TV.METRICS4)
        + " | test " + TV.fauc(res["test"], TV.METRICS4) + f"  → {TV.rel(out_dir)}")
    return res


# ------------------------------------------------------------------ parity
PARITY_SKIP = ("eval_s", "elapsed_s", "secs_per_step", "step")


def first_jsonl(path):
    """读 jsonl 第一行（空文件 → None）。"""
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                return json.loads(ln)
    return None


def run_parity(D, a, out_root, hp, log):
    """父类 vs `vision_mode=pool` 变体：同 seed / 同 30 步 / 同评测步频，逐字段比 val_log 首行。"""
    steps = int(a.steps) or 30
    a = copy.copy(a)
    a.steps = steps
    a.eval_every = steps
    a.log_every = steps
    a.train_scores = False
    a.eval_harness = "off"
    a.redo = True
    hp.steps = steps
    hp.eval_every = steps
    hp.log_every = steps
    seed = int(a.seeds[0])
    extra = extra_meta(D, a)
    lines = {}
    for kind in ("parent", "pool"):
        out = os.path.join(out_root, "parity", kind, f"seed{seed}")
        log(f"[parity] {kind} → {TV.rel(out)}")
        if kind == "parent":
            train_one_img(D, seed, out, hp, a, log=log, extra=extra, model_kind="parent")
        else:                                     # 变体池化模式：构造/前向都必须与父类逐位一致
            aa = copy.copy(a)
            aa.vision_mode = "pool"
            train_one_img(D, seed, out, hp, aa, log=log, extra=extra, model_kind="img")
        lines[kind] = first_jsonl(os.path.join(out, "val_log.jsonl"))
    rp, rq = lines["parent"] or {}, lines["pool"] or {}
    keys = sorted(set(rp) | set(rq))
    diff = {k: [rp.get(k), rq.get(k)] for k in keys if k not in PARITY_SKIP and rp.get(k) != rq.get(k)}
    report = {"seed": seed, "steps": steps, "skip_fields": list(PARITY_SKIP),
              "parent": rp, "pool": rq, "n_diff": len(diff), "diff": diff,
              "ok": bool(rp) and bool(rq) and not diff,
              "note": "除耗时外所有 val 指标逐字段相同；pool 模式在 score_units 里直接 return super()"}
    TV.dump_json(os.path.join(out_root, "parity_report.json"), report)
    log("[parity] parent: " + json.dumps(rp, ensure_ascii=False, sort_keys=True))
    log("[parity] pool  : " + json.dumps(rq, ensure_ascii=False, sort_keys=True))
    log(f"[parity] 结果：{'OK（逐字段一致）' if report['ok'] else 'DIFF ' + json.dumps(diff, ensure_ascii=False)}")
    return report


# ------------------------------------------------------------------ CLI
def build_parser():
    """构建 flat CLI（与 `train_ctr_rm_v5.py train` 同名参数 + 图像侧新增参数）。"""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p = ap
    g = p.add_argument_group("数据")
    g.add_argument("--data-dir", default=DS.DATA)
    g.add_argument("--split-dir", default=DS.SPLIT_DIR)
    g.add_argument("--inputs", default="both", choices=INPUTS)
    g.add_argument("--text", default="A+B")
    g.add_argument("--ocr", choices=("on", "off"), default="off")
    g.add_argument("--qwen-dir", default=None)
    g.add_argument("--max-tokens", type=int, default=DS.MAX_TOKENS)
    g.add_argument("--max-n", type=int, default=DS.MAX_IMAGES)
    g.add_argument("--workers", type=int, default=16)
    for key in ("vision", "plan", "ocr", "title", "tokens"):
        g.add_argument(f"--{key}-npz", default=None, help=f"覆盖 {key} 特征路径")
    g.add_argument("--plan-dir", dest="plan_dir_path", default=None)
    g.add_argument("--ocr-lines", dest="ocr_lines_path", default=None)
    g.add_argument("--vision-siglip-npz", default=None, help="覆盖 SigLIP pooled npz（默认见 img_paths）")
    g.add_argument("--patch-npz", default=None, help="覆盖 patch4 npz（默认见 img_paths）")
    g.add_argument("--vision-qwen-npz", default=None, help="覆盖 Qwen3-VL pooled npz（默认见 img_paths）")
    g.add_argument("--vision-path", default=None, help="直接给 ImgV5Data 的 pooled npz（优先于上面两个）")
    g.add_argument("--patch-bulk", action="store_true", help="patch 全量并行 pread（默认逐 aweme 懒加载 + LRU）")
    g.add_argument("--patch-nimg", type=int, default=4,
                   help="每样本读多少张图的 patch（默认 4=老限制；8 只对 v2/patchcat 开放）")
    g.add_argument("--id-min-freq", type=int, default=1)
    g.add_argument("--tok-min-freq", type=int, default=5)
    g.add_argument("--drop-id-fields", nargs="*", default=[])

    g = p.add_argument_group("图像侧结构（新增）")
    g.add_argument("--vision-mode", choices=VISION_MODES, default="dual",
                   help="默认 dual（定案结构）；其余为 experimental")
    g.add_argument("--encoder", choices=ENCODERS, default="siglip384",
                   help="默认 siglip384（定案底座）；clipL14/qwen3vlemb2b 仅对照")
    g.add_argument("--vision-dropout", type=float, default=0.05)
    g.add_argument("--patch-dropout", type=float, default=0.15, help="只对 v2/v3 的 patch token 生效")
    g.add_argument("--query-dropout", type=float, default=0.10, help="v3：训练时按样本丢 q_id / q_plan")
    g.add_argument("--attn-dropout", type=float, default=0.10)
    g.add_argument("--drop-path", type=float, default=0.10)

    g = p.add_argument_group("训练（与 v5 同名同义）")
    g.add_argument("--pair-type", choices=("inter", "both"), default="both")
    g.add_argument("--alpha", type=float, default=0.5)
    g.add_argument("--batch", type=int, default=128)
    g.add_argument("--lr", type=float, default=1e-4)
    g.add_argument("--wd", type=float, default=0.1)
    g.add_argument("--dropout", type=float, default=0.3)
    g.add_argument("--clip", type=float, default=5.0)
    g.add_argument("--epochs", type=float, default=2.0)
    g.add_argument("--steps", type=int, default=0)
    g.add_argument("--warmup", type=float, default=0.05)
    g.add_argument("--seeds", type=int, nargs="+", default=[42])
    g.add_argument("--eval-every", type=int, default=200)
    g.add_argument("--log-every", type=int, default=100)
    g.add_argument("--train-eval-pairs", type=int, default=20000)
    g.add_argument("--id-init-std", type=float, default=0.0)
    g.add_argument("--missing-pad-zero", action="store_true")

    g = p.add_argument_group("断点续训")
    g.add_argument("--state-every", type=int, default=0,
                   help="每 N 步原子写 trainer_state.pt（0 = 跟 --eval-every 一致，默认 200）")
    g.add_argument("--resume", default="",
                   help="auto = out 目录有 trainer_state.pt 就续到 --steps；也可给显式 .pt 路径；空 = 从头开始")

    g = p.add_argument_group("设备 / 产物")
    g.add_argument("--device", default="cuda",
                   help="cuda / cuda:N（默认）；cpu 必须同时给 --allow-cpu")
    g.add_argument("--allow-cpu", action="store_true",
                   help="显式允许 CPU（仅限单测 / ≤20 步合成 smoke）；会打印 [WARN] 使用 CPU 训练")
    g.add_argument("--gpu", type=int, default=None, help="进程内 torch.cuda.set_device（配合 CUDA_VISIBLE_DEVICES）")
    g.add_argument("--threads", type=int, default=8)
    g.add_argument("--no-tf32", action="store_true")
    g.add_argument("--deterministic", dest="deterministic", action="store_true", default=True)
    g.add_argument("--no-deterministic", dest="deterministic", action="store_false")
    g.add_argument("--score-bs", type=int, default=512)
    g.add_argument("--train-scores", dest="train_scores", action="store_true", default=True)
    g.add_argument("--no-train-scores", dest="train_scores", action="store_false")
    g.add_argument("--out", default="", help=f"run 根目录（默认 {DEFAULT_OUT}/<model_tag>/）")
    g.add_argument("--name", default="", help="覆盖 model_tag")
    g.add_argument("--eval-harness", choices=("import", "subprocess", "off"), default="off")
    g.add_argument("--eval-B", type=int, default=2000)
    g.add_argument("--eval-seed", type=int, default=0)
    g.add_argument("--eval-cluster", choices=("dyadic", "two_way", "url_a", "urlpair"), default="dyadic")
    g.add_argument("--config", default=None,
                   help="yaml 配置文件：读到的顶层键先当 argparse 默认值，命令行参数仍可覆盖")
    g.add_argument("--redo", action="store_true")
    g.add_argument("--parity", action="store_true", help="只跑父类 vs pool 的 30 步逐字段对照")
    return ap


def apply_yaml_config(ap, argv):
    """`--config` 预扫描：yaml 顶层键设为 argparse **默认值**（命令行仍然优先）。返回 yaml 路径或 None。

    只接受 parser 里真实存在的 dest（拼错必须报错，不能静默忽略——配置写错比跑挂更贵）。
    定案配置：`model/ctr_rm_v5_img_siglip_dual.yaml`。
    """
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    known, _ = pre.parse_known_args(argv)
    path = known.config
    if not path:
        return None
    import yaml
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"--config 需要 yaml 顶层是 mapping，收到 {type(raw).__name__}：{path}")
    dests = {act.dest for act in ap._actions if act.dest not in ("help", "config")}
    bad = sorted(set(raw) - dests)
    if bad:
        raise ValueError(f"{path} 里有未知配置键 {bad}；可用键见 --help")
    ap.set_defaults(**raw)
    return path


def main(argv=None):
    """入口：数据装载 → 逐 seed 训练 →（可选）harness / parity。"""
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = build_parser()
    cfg_path = apply_yaml_config(ap, argv)       # yaml 先当默认值，命令行覆盖
    a = ap.parse_args(argv)
    a.inputs_ocr = (a.ocr == "on")
    if a.gpu is not None:
        import torch as _t
        if _t.cuda.is_available():
            _t.cuda.set_device(int(a.gpu))
    if a.parity:
        # parity 的两次运行都必须是 pool 语义；cfg.vision_mode 也要是 pool，否则 ckpt 配置与权重不自洽
        a.vision_mode = "pool"
    tag = model_tag(a)
    out_root = a.out or os.path.join(DEFAULT_OUT, tag)
    model_dir = out_root if a.parity else os.path.join(out_root, tag)
    os.makedirs(model_dir, exist_ok=True)
    log = TV.Logger(os.path.join(model_dir, "train.log"))
    t0 = time.time()
    log(f"==== image-side variants：mode={a.vision_mode} encoder={a.encoder} inputs={a.inputs} text={a.text} "
        f"gpu={a.gpu} config={cfg_path or '-'} → {TV.rel(model_dir)}")
    try:
        D = build_img_data(a, a.inputs, a.text, log)
        dev = D.to(TV.setup_torch(a)).dev
        if dev.type == "cpu":
            log("[WARN] 使用 CPU 训练（--allow-cpu）：仅限单测 / ≤20 步合成 smoke，不能作为训练结果")
        hp = TV.make_hp(a)
        hp.steps = hp.steps or DS.plan_steps(D.pairs["train"], D.ctr20_idx("train", "both"), hp.pair_type,
                                             hp.batch, hp.epochs)
        D.cfg = dataclasses.replace(D.cfg, dropout=hp.dropout, id_init_std=a.id_init_std,
                                    missing_learnable=not a.missing_pad_zero)
        log("[data] " + json.dumps({"n_units": D.units.n, "n_awemes": len(D.awemes),
                                    "vision_dim": D.cfg.vision_dim, "vision_mode": D.cfg.vision_mode,
                                    "patch": D.patch_stats()}, ensure_ascii=False))
        if a.parity:
            rep = run_parity(D, a, out_root, hp, log)
            log(f"==== parity 完成：ok={rep['ok']}（{time.time() - t0:.0f}s）")
            return 0 if rep["ok"] else 3
        extra = extra_meta(D, a)
        settings = {"task": "CTR RM v5 image-side variants", "model_tag": tag, "config": cfg_path,
                    "vision_mode": a.vision_mode,
                    "encoder": a.encoder, "inputs": a.inputs, "text": a.text, "ocr": a.inputs_ocr,
                    "seeds": list(a.seeds), "hp": dataclasses.asdict(hp), "regularizers": extra["regularizers"],
                    "data": {"data_dir": TV.rel(a.data_dir), "split_dir": TV.rel(a.split_dir),
                             "n_units": D.units.n, "n_awemes": len(D.awemes), "vision_dim": D.cfg.vision_dim,
                             "id_cards": D.cards, "id_dims": D.dims, "need": dict(D.need),
                             "patch": D.patch_stats()},
                    "select": "按 val inter-AUC 最优存 ckpt（严格更优才换）",
                    "eval_harness": a.eval_harness, "args": vars(a), "device": str(dev),
                    "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        TV.dump_json(os.path.join(model_dir, "settings.json"), settings)
        results = {}
        for seed in a.seeds:
            results[seed] = train_one_img(D, seed, os.path.join(model_dir, f"seed{seed}"), hp, a,
                                          log=log, extra=extra)
        if a.eval_harness != "off" and results:
            want = ["val", "test"] + (["train"] if a.train_scores else [])
            files = [os.path.join(model_dir, f"seed{s}", f"scores_{sp}.npz") for s in a.seeds for sp in want]
            files = [f for f in files if os.path.isfile(f)]
            res_h, status = TV.run_harness(a.split_dir, files, a, model_dir, log, expected_seeds=a.seeds)
            for seed, r in results.items():
                TV.attach_harness(res_h, status, seed, r, log)
                TV.dump_json(os.path.join(model_dir, f"seed{seed}", "metrics.json"), r)
            log(f"[harness] status={status}")
        settings.update(status="done", finished_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                        secs=round(time.time() - t0, 1),
                        results={int(s): {"best_step": r["select"]["best_step"],
                                          "best_val_inter_auc": r["select"]["best_val_inter_auc"],
                                          "val": {k: r["val"].get(k) for k in TV.METRICS4},
                                          "test": {k: r["test"].get(k) for k in TV.METRICS4},
                                          "vision_params": r["vision"]["params"],
                                          "n_params_trainable": r["n_params_trainable"],
                                          "secs": r["secs"]} for s, r in results.items()})
        TV.dump_json(os.path.join(model_dir, "settings.json"), settings)
        log(f"==== 完成：{len(results)} 个 seed，{time.time() - t0:.0f}s → {TV.rel(model_dir)}")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())