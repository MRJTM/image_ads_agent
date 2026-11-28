#!/usr/bin/env python3
"""网页桌面：桌面图标 + iframe 窗口 + 真实 pty 终端。端口 9005。"""
import argparse
import base64
import fcntl
import json
import os
import pty
import select
import shutil
import signal
import socket
import struct
import subprocess
import termios
import time
from datetime import datetime
from urllib.parse import urlsplit

from flask import Flask, jsonify, request, send_from_directory
from flask_sock import Sock

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=os.path.join(BASE, "static"), static_url_path="/static")
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
sock = Sock(app)

BROWSER_URL = os.environ.get("DESKTOP_BROWSER_URL", "http://{host}:9004/")
VIZ_URL = os.environ.get(
    "DESKTOP_VIZ_URL", "http://{host}:9003/rollout_viz/run_20261121T215526/"
)


def _abs(tpl, host):
    """模板里没有 {host} 就是绝对 URL（公网 export 场景），原样返回。"""
    return tpl if "{host}" not in tpl else tpl.format(host=host)


def _target_host():
    """当前页面主机名（保留 IPv6 方括号写法）。"""
    host = urlsplit("//" + (request.host or "127.0.0.1:9005")).hostname or "127.0.0.1"
    return "[%s]" % host if ":" in host else host


def _gpu():
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=3,
        )
    except Exception:
        return None
    if p.returncode != 0:
        return None
    rows = []
    for line in p.stdout.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 3:
            rows.append({"name": parts[0], "util": parts[1], "mem_used": parts[2]})
    return rows or None


def _disk(path):
    try:
        u = shutil.disk_usage(path)
        return {"path": path, "total_gb": round(u.total / 2**30, 1),
                "used_gb": round(u.used / 2**30, 1),
                "free_gb": round(u.free / 2**30, 1),
                "used_pct": round(u.used * 100.0 / u.total, 1)}
    except Exception:
        return None


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "desktop.html")


@app.get("/api/apps")
def api_apps():
    host = _target_host()
    return jsonify({
        "port": 9005,
        "apps": [
            {"id": "browser", "name": "浏览器", "icon": "🌐", "type": "iframe",
             "url": _abs(BROWSER_URL, host), "desc": "真实 Chromium，可登录"},
            {"id": "viz", "name": "可视化", "icon": "📊", "type": "iframe",
             "url": _abs(VIZ_URL, host), "desc": "rollout 可视化"},
            {"id": "term", "name": "终端", "icon": "⌨️", "type": "terminal",
             "url": "", "desc": "bash 终端（pty）"},
            {"id": "sys", "name": "系统", "icon": "📈", "type": "system",
             "url": "", "desc": "GPU / 磁盘 / 负载"},
        ],
    })


@app.get("/api/sys")
def api_sys():
    try:
        load = list(os.getloadavg())
    except Exception:
        load = None
    try:
        up = float(open("/proc/uptime").read().split()[0])
    except Exception:
        up = None
    disks = []
    seen = set()
    for path in ("/", "/mnt/bn", "/mnt/local/localcache00"):
        if path in seen or not os.path.exists(path):
            continue
        seen.add(path)
        d = _disk(path)
        if d:
            disks.append(d)
    gpu = _gpu()
    return jsonify({
        "hostname": socket.gethostname(),
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "epoch": time.time(),
        "load": load,
        "cpu_count": os.cpu_count(),
        "uptime_sec": round(up) if up is not None else None,
        "disks": disks,
        "gpu": gpu,
        "gpu_ok": gpu is not None,
        "port": 9005,
    })


def _setsize(fd, rows, cols):
    try:
        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", int(rows), int(cols), 0, 0))
    except Exception:
        pass


@sock.route("/ws/term")
def ws_term(ws):
    pid, fd = pty.fork()
    if pid == 0:  # child: 登录 + 交互式 bash
        try:
            os.environ["TERM"] = "xterm-256color"
            os.environ.setdefault("LANG", "C.UTF-8")
            os.environ.setdefault("COLORTERM", "truecolor")
            os.execvp("bash", ["bash", "-l", "-i"])
        except Exception:
            os._exit(127)

    _setsize(fd, 24, 80)
    try:
        ws.send(json.dumps({"t": "ready", "pid": pid}))
    except Exception:
        pass

    try:
        while True:
            try:
                r, _, _ = select.select([fd], [], [], 0.02)
            except (OSError, ValueError):
                break
            if fd in r:
                try:
                    data = os.read(fd, 65536)
                except OSError:
                    break
                if not data:
                    break
                try:
                    ws.send(data)
                except Exception:
                    break
                continue

            try:
                msg = ws.receive(timeout=0.02)
            except Exception:
                break  # ConnectionClosed
            if msg is None:
                continue

            if isinstance(msg, bytes):
                try:
                    os.write(fd, msg)
                except OSError:
                    break
                continue

            obj = None
            s = msg.strip()
            if s.startswith("{"):
                try:
                    obj = json.loads(s)
                except Exception:
                    obj = None
            if isinstance(obj, dict):
                t = obj.get("t")
                if t == "resize":
                    _setsize(fd, obj.get("rows", 24), obj.get("cols", 80))
                elif t == "in":
                    try:
                        raw = base64.b64decode(obj.get("d", ""))
                    except Exception:
                        raw = b""
                    if raw:
                        try:
                            os.write(fd, raw)
                        except OSError:
                            break
                continue
            # 兼容纯文本输入
            if msg:
                try:
                    os.write(fd, msg.encode("utf-8", "replace"))
                except OSError:
                    break
    finally:
        try:
            os.close(fd)
        except Exception:
            pass
        try:
            if os.getpgid(pid) == pid:  # pty.fork 的子进程是组长
                os.killpg(pid, signal.SIGHUP)
            else:
                os.kill(pid, signal.SIGHUP)
        except Exception:
            pass
        for _ in range(20):
            try:
                if os.waitpid(pid, os.WNOHANG)[0]:
                    break
            except Exception:
                break
            time.sleep(0.02)
        else:
            try:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
            except Exception:
                pass


def main():
    ap = argparse.ArgumentParser(description="web desktop on :9005")
    ap.add_argument("--host", default="::")
    ap.add_argument("--port", type=int, default=9005)
    ap.add_argument("--no-reload", action="store_true")
    args = ap.parse_args()
    app.run(host=args.host, port=args.port, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()