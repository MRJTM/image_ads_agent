#!/bin/bash
set -x
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
RD=$M/tmp/output/$(date -u +%Y%m%d_%H%M%S)_lib_diag
mkdir -p "$RD"
L=$RD/lib_diag.log
{
  echo "=== dist-packages nvidia libs ==="
  ls -d /usr/local/lib/python3.11/dist-packages/nvidia/*/lib 2>/dev/null
  echo "=== site-packages nvidia libs ==="
  ls -d /usr/local/lib/python3.11/site-packages/nvidia/*/lib 2>/dev/null
  echo "=== find libnccl ==="
  find /usr/local/lib/python3.11 -name 'libnccl.so*' 2>/dev/null | head
  echo "=== torch/lib nccl ==="
  ls /usr/local/lib/python3.11/dist-packages/torch/lib 2>/dev/null | grep -i nccl
  echo "=== ldconfig nccl ==="
  ldconfig -p 2>/dev/null | grep -i nccl
  echo "=== cuda dirs ==="
  ls -d /usr/local/cuda*/lib64 2>/dev/null
  echo DONE
} > "$L" 2>&1
