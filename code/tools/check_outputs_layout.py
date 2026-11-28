"""检查 outputs/ 是否符合 PRD.md 的目录规范（CI/提交前跑一遍）。

规则：
1. outputs/ 根目录只允许 `YYYYMMDD_HHMMSS_任务名/` 子目录、`overview.md`，以及过渡期的 `rl/`。
2. 不允许任何散文件（日志、json、md 报告）留在 outputs/ 根目录。
3. 每个 `YYYYMMDD_HHMMSS_*` 目录必须在 overview.md 里出现（否则重跑 make_outputs_overview.py）。
4. 目录内应有产出物：`settings.json` 或 `eval_settings.json` 或 `results.txt` 或 `report.md` 至少一个。

用法：
  python3 code/tools/check_outputs_layout.py          # 有违规时退出码 1
  python3 code/tools/check_outputs_layout.py --fix    # 只做安全修复：重建 overview.md
"""
import argparse
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, "outputs")
PAT = re.compile(r"^\d{8}_\d{6}_.+")
ALLOW_DIRS = {"rl"}
ALLOW_FILES = {"overview.md", "keepalive.log"}  # keepalive.log 是过渡期例外：2026-11-25 前启动的 RL 心跳进程仍写这个路径，脚本已改为 tmp/logs/
PRODUCTS = ("settings.json", "eval_settings.json", "results.txt", "report.md", "metrics.jsonl")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fix", action="store_true", help="重建 overview.md")
    args = ap.parse_args()

    if args.fix:
        subprocess.run([sys.executable, os.path.join(
            REPO, "code/reward/ctr/scripts/make_outputs_overview.py")], check=False)

    overview_path = os.path.join(OUT, "overview.md")
    overview = open(overview_path).read() if os.path.exists(overview_path) else ""

    problems = []
    warnings = []
    runs = []
    for e in sorted(os.listdir(OUT)):
        p = os.path.join(OUT, e)
        if os.path.isdir(p):
            if e in ALLOW_DIRS:
                continue
            if not PAT.match(e):
                problems.append(f"目录名不合规（应为 YYYYMMDD_HHMMSS_任务名）: outputs/{e}")
                continue
            runs.append(e)
            entries = os.listdir(p)
            if not entries:
                problems.append(f"空目录（无任何产出）: outputs/{e}")
            elif not any(os.path.exists(os.path.join(p, f)) for f in PRODUCTS):
                warnings.append(f"目录内无标准产出文件（settings/metrics/results/report）: outputs/{e}")
            if f"`{e}`" not in overview:
                problems.append(f"overview.md 未收录: outputs/{e}")
        elif e not in ALLOW_FILES:
            problems.append(f"outputs 根目录有散文件（应放 tmp/logs/）: outputs/{e}")

    for w in warnings:
        print("  warn:", w)

    if problems:
        print(f"发现 {len(problems)} 处违规：")
        for x in problems:
            print("  -", x)
        print("\n修复：散文件 mv 到 tmp/logs/；目录改名或移出；然后 python3 code/tools/check_outputs_layout.py --fix")
        return 1

    print(f"outputs 合规：{len(runs)} 个 run 目录，overview.md 已覆盖"
          + (f"（{len(warnings)} 条 warning）" if warnings else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())