#!/usr/bin/env bash
# Start the remote browser. Listens on IPv6 wildcard (::) because `mlx export
# --public` forwards to the pod's IPv6 address; on Linux `::` also accepts IPv4.
set -euo pipefail
cd "$(dirname "$0")"

export HOME="${HOME:-/home/tiger}"
PY="${PYTHON_BIN:-/usr/bin/python3}"
PORT="${PORT:-9020}"
CDP_PORT="${CDP_PORT:-9222}"

"$PY" - <<'EOF' 2>/dev/null || "$PY" -m pip install --user flask flask-sock websocket-client
import flask, flask_sock, websocket
EOF

exec "$PY" app.py --host :: --port "$PORT" --cdp-port "$CDP_PORT" "$@"