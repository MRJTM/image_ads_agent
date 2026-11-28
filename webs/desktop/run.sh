#!/usr/bin/env bash
# 启动网页桌面。监听 ::（IPv6 通配，Linux 下同时接受 IPv4）。
set -euo pipefail
cd "$(dirname "$0")"

export HOME="${HOME:-/home/tiger}"
PY="${PYTHON_BIN:-/usr/bin/python3}"
PORT="${PORT:-9005}"

exec "$PY" app.py --host :: --port "$PORT" "$@"