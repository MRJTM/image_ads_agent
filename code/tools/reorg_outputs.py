"""整理 tmp/output/ 目录，使其符合 PRD.md 的命名规范。

- tmp/output/ 根目录只允许：`YYYYMMDD_HHMMSS_任务名/` 子目录 + overview.md
- 临时产物（日志、心跳、探针、smoke json、orchestrator state）→ tmp/
- 训练数据（pairs csv/json）→ tmp/benchmark/<数据集>/feature/<date>_plan_infer_gemini-3.8-flash/plan_pairs/
- 结构：RL 保留 tmp/output/rl/<run>/ 二级结构（代码约定）

用法：
  python3 code/tools/reorg_outputs.py --dry-run   # 只打印计划
  python3 code/tools/reorg_outputs.py             # 执行
  python3 code/tools/reorg_outputs.py --undo /path/to/manifest.json
"""
import argparse
import json
import os
import re
import shutil
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, "tmp/output")
TMP = os.path.join(REPO, "tmp")
FEED = os.path.join(REPO, "tmp/benchmark/20261001_20261030_feed")
STAMP = time.strftime("%Y%m%d_%H%M%S")
PAT = re.compile(r"^\d{8}_\d{6}_.+")

# 明确不是 run 的目录 → tmp 下对应位置
DIR_TO_TMP = {
    "keepalive": "logs/heartbeat/keepalive",
    "27b_hb": "logs/heartbeat/27b_hb",
    "lr_probe": "lr_probe",
    "plans_vl_smoke": "plans_vl_smoke",
    "plans_vl_smoke3": "plans_vl_smoke3",
}
# 实验族目录 → 补时间戳前缀
DIR_TO_RUN = {"autoresearch": "20261124_170158_autoresearch"}
# orchestrator scratch：数据进 tmp/benchmark/，其余进 tmp/plan_rm_auto
SCRATCH = "plan_rm_auto"


def plan_moves():
    moves = []
    for e in sorted(os.listdir(OUT)):
        p = os.path.join(OUT, e)
        if e == "overview.md" or e == "rl":
            continue
        if os.path.isdir(p):
            if e == SCRATCH:
                for f in sorted(os.listdir(p)):
                    src = os.path.join(p, f)
                    if not os.path.isfile(src):
                        continue
                    if f.startswith("pairs_") and f.endswith((".csv", ".json")):
                        dst = os.path.join(FEED, "feature/20261124_plan_infer_gemini-3.8-flash/plan_pairs", f)
                    else:
                        dst = os.path.join(TMP, SCRATCH, f)
                    moves.append((src, dst, f"{os.path.getsize(src)/1e6:.1f}MB"))
                continue
            if e in DIR_TO_TMP:
                moves.append((p, os.path.join(TMP, DIR_TO_TMP[e]), "dir"))
            elif e in DIR_TO_RUN:
                moves.append((p, os.path.join(OUT, DIR_TO_RUN[e]), "dir"))
            elif not PAT.match(e):
                moves.append((p, None, "UNCLASSIFIED"))
        else:
            if e == "keepalive.log":          # 仍在被心跳任务写入
                continue
            moves.append((p, os.path.join(TMP, "logs", f"archive_{STAMP}", e),
                          f"{os.path.getsize(p)/1e6:.2f}MB"))
    return moves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--undo", help="按 manifest 反向移动")
    args = ap.parse_args()

    if args.undo:
        man = json.load(open(args.undo))
        n = 0
        for src, dst in reversed(man["moves"]):
            if os.path.exists(dst) and not os.path.exists(src):
                os.makedirs(os.path.dirname(src), exist_ok=True)
                shutil.move(dst, src)
                n += 1
        print(f"undone {n} moves")
        return

    moves = plan_moves()
    bad = [m for m in moves if m[1] is None]
    print(f"{len(moves)} moves planned, {len(bad)} unclassified")
    for src, dst, note in moves:
        rel_src = os.path.relpath(src, REPO)
        rel_dst = "UNCLASSIFIED" if dst is None else os.path.relpath(dst, REPO)
        print(f"  {rel_src}  ->  {rel_dst}   [{note}]")
    if args.dry_run or bad:
        if bad:
            print("\n有未分类目录，先补 DIR_TO_TMP / DIR_TO_RUN 再执行")
        return

    done = []
    for src, dst, _ in moves:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(src, dst)
        done.append([src, dst])
    man = os.path.join(TMP, f"outputs_reorg_{STAMP}.json")
    os.makedirs(os.path.dirname(man), exist_ok=True)
    json.dump({"stamp": STAMP, "moves": done}, open(man, "w"), ensure_ascii=False, indent=1)
    print(f"\n完成 {len(done)} 项，manifest: {man}")


if __name__ == "__main__":
    main()