"""检查 tmp/output/ 是否符合 PRD.md 的目录规范（CI/提交前跑一遍）。

规则：
1. tmp/output/ 根目录只允许 `YYYYMMDD_HHMMSS_任务名/` 子目录、`README.md`、`overview.md`，以及 `rl/`、`_archive_submits/`、`_runtime_logs/`。
2. 不允许任何散文件（日志、json、md 报告）留在 tmp/output/ 根目录。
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
OUT = os.path.join(REPO, "tmp/output")
PAT = re.compile(r"^\d{8}_\d{6}_.+")
ALLOW_DIRS = {"rl", "_archive_submits", "_runtime_logs"}  # rl: 代码硬编码；_archive_submits: 未匹配提交包；_runtime_logs: 老 entry 脚本临时日志
ALLOW_FILES = {"overview.md", "README.md"}  # 本次整理新增 output/README.md
PRODUCTS = ("settings.json", "eval_settings.json", "results.txt", "report.md", "metrics.jsonl")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fix", action="store_true", help="重建 overview.md")
    args = ap.parse_args()

    if args.fix:
        subprocess.run([sys.executable, os.path.join(
            REPO, "code/reward/ctr/script/make_outputs_overview.py")], check=False)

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
                problems.append(f"目录名不合规（应为 YYYYMMDD_HHMMSS_任务名）: tmp/output/{e}")
                continue
            runs.append(e)
            entries = os.listdir(p)
            if not entries:
                problems.append(f"空目录（无任何产出）: tmp/output/{e}")
            elif not any(os.path.exists(os.path.join(p, f)) for f in PRODUCTS):
                warnings.append(f"目录内无标准产出文件（settings/metrics/results/report）: tmp/output/{e}")
            if f"`{e}`" not in overview:
                problems.append(f"overview.md 未收录: tmp/output/{e}")
        elif e not in ALLOW_FILES:
            problems.append(f"tmp/output 根目录有散文件（应放 tmp/output/_runtime_logs/）: tmp/output/{e}")

    for w in warnings:
        print("  warn:", w)

    if problems:
        print(f"发现 {len(problems)} 处违规：")
        for x in problems:
            print("  -", x)
        print("\n修复：散文件 mv 到 tmp/output/_runtime_logs/；目录改名或移出；然后 python3 code/tools/check_outputs_layout.py --fix")
        return 1

    print(f"tmp/output 合规：{len(runs)} 个 run 目录，overview.md 已覆盖"
          + (f"（{len(warnings)} 条 warning）" if warnings else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())