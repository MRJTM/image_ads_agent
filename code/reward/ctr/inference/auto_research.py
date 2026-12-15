#!/usr/bin/env python3
"""Plan-level CTR reward model 的自动研究编排器（过夜跑）。

阶段（可断点续跑，状态写 tmp/output/plan_rm_auto/state.json）：
  0. wait_data   等 revgen 把 27,394 个 carousel 反推完（并补跑失败项）
  1. feats       把 plan/prompt 编成 plan_emb.npz（CLIP 文本塔，形状对齐 vision_emb）
  2. labels      造三种 label 的 pairs CSV：真实 CTR(Δ20%) / 真实 CTR(Δ10%) / RM 蒸馏分数
  3. train       跑多个变体（arch / adapter / ablate / label），产物落 tmp/output/<stamp>_<name>/
  4. report      汇总 best val AUC，生成 tmp/output/<时间戳>_plan_rm_auto/report.md

用法：
  python3 code/reward/ctr/inference/auto_research.py --stage all
  python3 code/reward/ctr/inference/auto_research.py --stage train --force
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[4]) not in sys.path:
    sys.path.insert(0, str(_Path(__file__).resolve().parents[4]))
from code.paths import REPO_ROOT  # noqa: E402
REPO = str(REPO_ROOT)
FEED = os.path.join(REPO, "tmp/benchmark/20261001_20261030_feed")
PLAN_DIR = os.path.join(FEED, "feature", "20261124_plan_infer_gemini-3.8-flash")
PLAN_EMB = os.path.join(FEED, "feature/20261125_plan_emb_b32/plan_emb.npz")
CACHE = os.path.join(REPO, "tmp/cache/data")
OLD_CTR_CKPT = "full_v1"
# 规范（PRD.md）：tmp/output/ 只放 run 结果目录；scratch（state/log）进 tmp/，训练数据进 tmp/benchmark/
WORK = os.path.join(REPO, "tmp/plan_rm_auto")
PAIRS_DIR = os.path.join(FEED, "feature/20261124_plan_infer_gemini-3.8-flash/plan_pairs")
RUN_DIR = os.path.join(REPO, "tmp/output", time.strftime("%Y%m%d_%H%M%S") + "_plan_rm_auto")
STATE_PATH = os.path.join(WORK, "state.json")
PAIRS_ALL = os.path.join(FEED, "feed_pairs_all_v2_with_img_url.csv")
TOTAL_CAROUSELS = 27394



def log(msg: str) -> None:
    os.makedirs(WORK, exist_ok=True)
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(WORK, "auto.log"), "a") as f:
        f.write(line + "\n")


def load_state() -> Dict[str, Any]:
    if os.path.exists(STATE_PATH):
        return json.load(open(STATE_PATH))
    return {"done": {}, "runs": {}}


def save_state(st: Dict[str, Any]) -> None:
    os.makedirs(WORK, exist_ok=True)
    json.dump(st, open(STATE_PATH, "w"), ensure_ascii=False, indent=1)


def run(cmd: List[str], env: Optional[Dict[str, str]] = None, cwd: str = REPO) -> int:
    log("RUN: " + " ".join(cmd))
    e = dict(os.environ)
    e.update(env or {})
    p = subprocess.run(cmd, cwd=cwd, env=e)
    log(f"  -> exit {p.returncode}")
    return p.returncode


# ---------------- stage 0 ----------------
def stage_wait_data(st: Dict[str, Any], max_wait_h: float = 8.0) -> None:
    """等 revgen 把数据反推完：跑满 / 进程退出且数量稳定（允许少量失败）都算就绪。"""
    t0 = time.time()
    prev_n, stable, retried = -1, 0, 0
    while True:
        n = len(glob.glob(os.path.join(PLAN_DIR, "*.json")))
        running = subprocess.run(["pgrep", "-f", r"[m]isc/revgen\.py"], capture_output=True).returncode == 0
        log(f"data: {n}/{TOTAL_CAROUSELS} (revgen running={running})")
        if n >= TOTAL_CAROUSELS:
            break
        if not running:
            if n == prev_n:
                stable += 1
            else:
                stable = 0
            if stable >= 1:                     # 连续两次（相隔 3 分钟）数量不变 → 认为收敛
                log(f"revgen 结束且数量稳定（{n}），进入下一阶段")
                break
            if retried < 3:                     # 补跑失败 / 无图项
                retried += 1
                log(f"补跑缺失项（第 {retried} 次）")
                env = {}
                env_file = "/home/tiger/.config/modelhub-litellm/.env"
                if os.path.exists(env_file):
                    for ln in open(env_file):
                        if "=" in ln and not ln.strip().startswith("#"):
                            k, v = ln.strip().split("=", 1)
                            env[k.strip()] = v.strip()
                run([sys.executable, "code/reward/ctr/misc/revgen.py", "--limit", str(TOTAL_CAROUSELS),
                     "--workers", "24", "--resume", "--min-imgs", "1"], env=env)
        if time.time() - t0 > max_wait_h * 3600:
            log("等待超时，带着当前数据继续")
            break
        prev_n = n
        time.sleep(180)
    st["done"]["wait_data"] = len(glob.glob(os.path.join(PLAN_DIR, "*.json")))
    save_state(st)


# ---------------- stage 1 ----------------
def stage_feats(st: Dict[str, Any]) -> None:
    for attempt in range(3):
        rc = run([sys.executable, "code/reward/ctr/data/prepare_plan_feats.py", "--out", PLAN_EMB, "--workers", "12"])
        if rc == 0:
            break
        log(f"feats 失败，第 {attempt+1} 次重试")
        time.sleep(30)
    # train_ctr_rm_v1.py 从 cache-dir 读 vision-emb 文件名，这里放一份
    os.makedirs(CACHE, exist_ok=True)
    shutil.copyfile(PLAN_EMB, os.path.join(CACHE, "plan_emb.npz"))
    import numpy as np
    with np.load(PLAN_EMB, allow_pickle=False) as z:
        st["done"]["feats"] = len(z.files)
    save_state(st)
    log(f"feats: {st['done']['feats']} 条")


# ---------------- stage 2 ----------------
def _load_pairs() -> List[Dict[str, str]]:
    with open(PAIRS_ALL, newline="") as f:
        return list(csv.DictReader(f))


def _write_pairs(rows: List[Dict[str, str]], path: str) -> str:
    if not rows:
        raise RuntimeError(f"没有 pair 可写: {path}")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return path


def score_carousels_rm(cids_needed: set) -> Dict[str, float]:
    """用现成 CTR RM（full_v1）给 carousel 打分（分数是广告内相对分）。"""
    import numpy as np
    import torch
    from code.reward.ctr.data import dataset as D
    from code.reward.ctr.model.ctr_rm_v1 import CTRRewardModelV1

    cache_out = os.path.join(WORK, "rm_scores.json")
    if os.path.exists(cache_out):
        return json.load(open(cache_out))

    run_dir = None
    for cand in sorted(glob.glob(os.path.join(REPO, "tmp/output", f"*{OLD_CTR_CKPT}"))):
        if os.path.exists(os.path.join(cand, "ckpt.pt")):
            run_dir = cand
    if run_dir is None:
        raise RuntimeError("找不到 full_v1 ckpt")
    ckpt = torch.load(os.path.join(run_dir, "ckpt.pt"), map_location="cpu")
    model = CTRRewardModelV1(struct_dim=ckpt["struct_dim"])
    sd = {k: v for k, v in ckpt["model"].items()}
    # 旧 ckpt 参数名前缀 vision_pool.* -> 现模型 vision_enc.pool.*（仅前缀重命名，权重一一对应）
    remap = {}
    for k in list(sd):
        if k.startswith("vision_pool."):
            remap["vision_enc.pool." + k[len("vision_pool."):]] = sd.pop(k)
    sd.update(remap)
    model.load_state_dict(sd)
    model.eval()

    with np.load(os.path.join(CACHE, "vision_emb.npz"), allow_pickle=False) as z:
        vision = {k: z[k] for k in z.files}
    with np.load(os.path.join(CACHE, "text_emb.npz"), allow_pickle=False) as z:
        text = {k: z[k] for k in z.files}
    vocab = ckpt["vocab"]

    rows = _load_pairs()
    ds = D.PairDataset(rows, vision, text, vocab)
    scores: Dict[str, float] = {}
    buf_ids: List[str] = []
    buf: List[tuple] = []
    log(f"RM 打分：{len(ds)} 对 / {len(cids_needed)} 个目标 carousel")

    def side_tensors(side):
        vision_, mask, title, query, struct, _ocr, _mask = side
        return (torch.from_numpy(vision_[None].astype("float32")),
                torch.from_numpy(mask[None]),
                torch.from_numpy(title[None].astype("float32")),
                torch.from_numpy(query[None].astype("float32")),
                torch.from_numpy(struct[None].astype("float32")))

    def flush():
        if not buf:
            return
        try:
            cats = [torch.cat([b[i] for b in buf], dim=0) for i in range(5)]
            with torch.no_grad():
                out = model.score(*cats).view(-1).tolist()
            for cid, s in zip(buf_ids, out):
                scores.setdefault(cid, float(s))
        except Exception as e:
            log(f"  打分 batch 失败: {e}")
        buf.clear()
        buf_ids.clear()

    n = 0
    for i in range(len(ds)):
        item = ds[i]
        sa, sb = item[0:7], item[7:14]
        ca, cb = str(rows[i]["aweme_a"]), str(rows[i]["aweme_b"])
        for cid, side in ((ca, sa), (cb, sb)):
            if cid in cids_needed and cid not in scores:
                buf_ids.append(cid)
                buf.append(side_tensors(side))
        if len(buf_ids) >= 128:
            flush()
        if i % 20000 == 0 and i:
            log(f"  打分进度 {i}/{len(ds)}，已得 {len(scores)} 个分")
    flush()
    json.dump(scores, open(cache_out, "w"))
    log(f"RM 打分完成：{len(scores)} 个 carousel 有分")
    return scores


def stage_labels(st: Dict[str, Any]) -> None:
    rows = _load_pairs()
    have = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(PLAN_DIR, "*.json"))}

    def usable(r: Dict[str, str]) -> bool:
        return r["aweme_a"] in have and r["aweme_b"] in have

    base = [r for r in rows if usable(r)] if not os.path.exists(os.path.join(PAIRS_DIR, "pairs_base.json")) else None
    if base is not None:
        json.dump(base, open(os.path.join(PAIRS_DIR, "pairs_base.json"), "w"))
    else:
        base = json.load(open(os.path.join(PAIRS_DIR, "pairs_base.json")))
    log(f"两侧都有 plan 的 pair: {len(base)}")

    def rel_diff(r: Dict[str, str]) -> float:
        try:
            a, b = float(r["ctr_a"]), float(r["ctr_b"])
        except Exception:
            return 0.0
        m = max(a, b, 1e-9)
        return abs(a - b) / m

    ctr20 = [r for r in base if float(r["show_a"] or 0) >= 50 and float(r["show_b"] or 0) >= 50 and rel_diff(r) >= 0.20]
    ctr10 = [r for r in base if float(r["show_a"] or 0) >= 50 and float(r["show_b"] or 0) >= 50 and rel_diff(r) >= 0.10]
    _write_pairs(ctr20, os.path.join(PAIRS_DIR, "pairs_ctr20.csv"))
    _write_pairs(ctr10, os.path.join(PAIRS_DIR, "pairs_ctr10.csv"))
    log(f"labels: ctr20={len(ctr20)} ctr10={len(ctr10)}")

    # RM 蒸馏 label：用 full_v1 的打分替换 ctr 列（pair 集合保持 base，便于同口径对比）
    try:
        scores = score_carousels_rm(set(have))
        rm_rows = []
        for r in base:
            a, b = scores.get(r["aweme_a"]), scores.get(r["aweme_b"])
            if a is None or b is None:
                continue
            q = dict(r)
            q["ctr_a"], q["ctr_b"] = str(a), str(b)
            rm_rows.append(q)
        _write_pairs(rm_rows, os.path.join(PAIRS_DIR, "pairs_rm.csv"))
        log(f"labels: rm-distill={len(rm_rows)}")
        st["done"]["rm_scores"] = len(scores)
    except Exception as e:
        log(f"RM 蒸馏 label 失败（跳过该分支）: {e}")

    st["done"]["labels"] = {"ctr20": len(ctr20), "ctr10": len(ctr10)}
    save_state(st)


# ---------------- stage 3 ----------------
RUNS = [
    # (name, pairs, extra args)
    ("plan_ctr20_pool", "pairs_ctr20.csv", []),
    ("plan_ctr10_pool", "pairs_ctr10.csv", []),
    ("plan_rm_distill", "pairs_rm.csv", []),
    ("plan_ctr20_transformer", "pairs_ctr20.csv", ["--vision-arch", "transformer"]),
    ("plan_ctr20_adapter", "pairs_ctr20.csv", ["--adapter"]),
    ("plan_ctr20_ablate_struct", "pairs_ctr20.csv", ["--ablate", "struct"]),
    ("plan_ctr10_transformer_adapter", "pairs_ctr10.csv", ["--vision-arch", "transformer", "--adapter"]),
]


def best_metrics(run_dir: str) -> Dict[str, Any]:
    mfile = os.path.join(run_dir, "metrics.jsonl")
    best = {"val_auc": -1}
    if not os.path.exists(mfile):
        return best
    for ln in open(mfile):
        try:
            m = json.loads(ln)
        except Exception:
            continue
        if (m.get("val_auc") or -1) > (best.get("val_auc") or -1):
            best = m
    return best


def stage_train(st: Dict[str, Any], force: bool = False) -> None:
    for name, pairs_file, extra in RUNS:
        pairs_path = os.path.join(WORK, pairs_file)
        if not os.path.exists(pairs_path):
            log(f"跳过 {name}: 缺 {pairs_file}")
            continue
        if name in st["runs"] and not force:
            log(f"跳过 {name}: 已跑过 ({st['runs'][name].get('best_val_auc')})")
            continue
        cmd = [sys.executable, "code/reward/ctr/train/train_ctr_rm_v1.py",
               "--run-name", name,
               "--pairs-csv", pairs_path,
               "--cache-dir", CACHE,
               "--vision-emb", "plan_emb.npz",
               "--epochs", "6", "--batch", "256", "--eval-every", "200",
               "--num-threads", "24"]
        cmd += extra
        env = {}
        if "ctr10" in pairs_file:
            env["CTR_MIN_REL_DIFF"] = "0.1"
        rc = run(cmd, env=env)
        if rc != 0:
            log(f"{name} 训练失败，跳过")
            continue
        # 找最新产物
        cands = sorted(glob.glob(os.path.join(REPO, "tmp/output", f"*_{name}")))
        if not cands:
            continue
        rd = cands[-1]
        bm = best_metrics(rd)
        st["runs"][name] = {"dir": os.path.relpath(rd, REPO),
                            "best_val_auc": bm.get("val_auc"),
                            "best_step": bm.get("step"),
                            "pairs": pairs_file,
                            "args": " ".join(extra)}
        save_state(st)
        log(f"{name}: best val AUC = {bm.get('val_auc')}")
        # 释放内存
        time.sleep(2)


# ---------------- stage 4 ----------------
def stage_report(st: Dict[str, Any]) -> None:
    base = None
    for cand in sorted(glob.glob(os.path.join(REPO, "tmp/output", "*full_v1"))):
        dj = os.path.join(cand, "done.json")
        if os.path.exists(dj):
            base = json.load(open(dj))
    lines = ["# Plan-level CTR reward model — 自动研究结果", ""]
    lines.append(f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"- 反推 carousel：{st['done'].get('wait_data')} / {TOTAL_CAROUSELS}")
    lines.append(f"- plan 特征：{st['done'].get('feats')}")
    labels = st["done"].get("labels") or {}
    lines.append(f"- pairs：ctr20={labels.get('ctr20')} / ctr10={labels.get('ctr10')}")
    lines.append("")
    lines.append("| run | pairs | 变体 | best val AUC | best step |")
    lines.append("|---|---|---|---|---|")
    if base:
        lines.append(f"| （基线）{OLD_CTR_CKPT}（图像输入） | 19.1w | pool+concat | {base.get('best_val_auc'):.4f} | {base.get('steps')} |")
    for name, info in sorted(st["runs"].items(), key=lambda kv: -(kv[1].get("best_val_auc") or 0)):
        auc = info.get("best_val_auc")
        lines.append(f"| {name} | {info.get('pairs')} | {info.get('args') or 'pool+concat'} | "
                     f"{auc:.4f} | {info.get('best_step')} |")
    lines.append("")
    ok = [(n, i.get("best_val_auc") or 0) for n, i in st["runs"].items()]
    if ok:
        best = max(ok, key=lambda x: x[1])
        lines.append(f"**最佳：{best[0]}，val AUC {best[1]:.4f}**")
    os.makedirs(RUN_DIR, exist_ok=True)
    open(os.path.join(RUN_DIR, "report.md"), "w").write("\n".join(lines) + "\n")
    log(f"report 写入 {RUN_DIR}/report.md")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "wait_data", "feats", "labels", "train", "report"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    st = load_state()
    t0 = time.time()
    if args.stage in ("all", "wait_data"):
        stage_wait_data(st)
    if args.stage in ("all", "feats"):
        stage_feats(st)
    if args.stage in ("all", "labels"):
        stage_labels(st)
    if args.stage in ("all", "train"):
        stage_train(st, force=args.force)
    if args.stage in ("all", "report"):
        stage_report(st)
    log(f"全部完成，用时 {(time.time() - t0) / 3600:.2f}h")
    return 0


if __name__ == "__main__":
    sys.exit(main())