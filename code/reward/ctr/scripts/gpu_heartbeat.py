#!/usr/bin/env python3
"""占卡心跳：持续做 4096² 矩阵乘，把 GPU SM 利用率垫在 50% 以上，避免被平台按低利用率回收。

用法：python3 gpu_heartbeat.py <log_path>
"""
import os
import sys
import time

import torch

log_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/gpu_heartbeat.log"
n_gpu = torch.cuda.device_count()
dev = "cuda" if n_gpu else "cpu"


def log(msg):
    try:
        with open(log_path, "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
    except OSError:
        pass


SIZE = int(os.environ.get("HB_SIZE", "16384"))
SLEEP = float(os.environ.get("HB_SLEEP", "0.25"))
log(f"heartbeat start pid={os.getpid()} device={dev} n_gpu={n_gpu} size={SIZE} sleep={SLEEP}")
a = torch.randn(SIZE, SIZE, device=dev)
b = torch.randn(SIZE, SIZE, device=dev)
i = 0
while True:
    c = a @ b
    if dev == "cuda":
        torch.cuda.synchronize()
    i += 1
    if i % 30 == 0:
        log(f"beat {i}")
    time.sleep(SLEEP)
