#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CTR RM v5（模型 / 训练入口）单测入口：一个进程里跑 test_v5_data + test_v5_model（torch 只 import 一次；FUSE 上冷启动慢）。
同目录下别的 test_v5_*.py（切分、harness 的单测）归各自的入口管，这里不碰。

用法：
  python3 code/reward/ctr/tests/run_v5_tests.py                     # 全部
  python3 code/reward/ctr/tests/run_v5_tests.py TestCli Learn       # 只跑 id 里含这些子串的测试类 / 方法
  python3 code/reward/ctr/tests/run_v5_tests.py -f                  # 第一个失败就停
只用 CPU + 合成数据：不读真实切分、不联网、不写 tmp/output。退出码：全过 0，否则 1。
"""
import os
import sys
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("OMP_NUM_THREADS", "4")
MODULES = ("code.reward.ctr.tests.test_v5_data", "code.reward.ctr.tests.test_v5_model",
           "code.reward.ctr.tests.test_v5_resume", "code.reward.ctr.tests.test_v5_text_encoder",
           "code.reward.ctr.tests.test_v5_final_freeze")


def flatten(suite):
    """loadTestsFromNames 给的是 套件 → 模块套件 → 类套件 → 用例：递归摊平到用例。"""
    for t in suite:
        if isinstance(t, unittest.TestSuite):
            yield from flatten(t)
        else:
            yield t


def main(argv):
    tests = list(flatten(unittest.defaultTestLoader.loadTestsFromNames(MODULES)))
    sel = [a for a in argv if not a.startswith("-")]
    if sel:
        tests = [t for t in tests if any(s in t.id() for s in sel)]
    if not tests:
        print(f"没有匹配的测试：{sel}", file=sys.stderr)
        return 2
    t0 = time.time()
    res = unittest.TextTestRunner(verbosity=2, stream=sys.stdout, failfast="-f" in argv).run(unittest.TestSuite(tests))
    print(f"Ran {res.testsRun} tests in {time.time() - t0:.1f}s → {'OK' if res.wasSuccessful() else 'FAILED'}"
          f"（failures {len(res.failures)}, errors {len(res.errors)}, skipped {len(res.skipped)}）")
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
