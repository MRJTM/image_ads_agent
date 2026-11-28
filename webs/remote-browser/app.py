#!/usr/bin/env python3
"""Remote browser: a real Chromium rendered to a web page, controllable by the user.

Flask serves the UI and REST endpoints; a WebSocket carries JPEG frames out and
CDP input events in.  A local Chromium is driven over the Chrome DevTools
Protocol (no Playwright needed).
"""
import argparse
import atexit
import base64
import json
import logging
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request

import websocket
from flask import Flask, jsonify, request, send_from_directory
from flask_sock import Sock

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")

VIEW_W, VIEW_H = 1280, 800
CHROME_CANDIDATES = [
    "/home/tiger/.cache/ms-playwright/chromium_headless_shell-1223/chrome-headless-shell-linux64/chrome-headless-shell",
]
CHROME_CANDIDATES += [
    os.path.expanduser("~/.cache/ms-playwright/chromium_headless_shell-1223/chrome-headless-shell-linux64/chrome-headless-shell"),
]
LOG = logging.getLogger("remote-browser")

app = Flask(__name__, static_folder=STATIC, static_url_path="")
sock = Sock(app)


# --------------------------------------------------------------------------
# CDP client (browser-level connection, flat sessions for every tab)
# --------------------------------------------------------------------------
class CDPError(RuntimeError):
    pass


class CDP:
    def __init__(self, ws_url):
        self.ws = websocket.create_connection(ws_url, timeout=60,
                                              suppress_origin=True)
        self._id = 0
        self._id_lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._pending = {}
        self._pending_lock = threading.Lock()
        self.closed = False
        self.listeners = []
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _next_id(self):
        with self._id_lock:
            self._id += 1
            return self._id

    def _raw_send(self, obj):
        data = json.dumps(obj)
        with self._send_lock:
            self.ws.send(data)

    def fire(self, method, params=None, session_id=None):
        """Send a command without waiting for its response (safe from reader thread)."""
        msg = {"id": self._next_id(), "method": method, "params": params or {}}
        if session_id:
            msg["sessionId"] = session_id
        self._raw_send(msg)

    def cmd(self, method, params=None, session_id=None, timeout=30):
        rid = self._next_id()
        ev = threading.Event()
        box = {}
        with self._pending_lock:
            self._pending[rid] = (ev, box)
        msg = {"id": rid, "method": method, "params": params or {}}
        if session_id:
            msg["sessionId"] = session_id
        try:
            self._raw_send(msg)
        except Exception:
            with self._pending_lock:
                self._pending.pop(rid, None)
            raise
        if not ev.wait(timeout):
            with self._pending_lock:
                self._pending.pop(rid, None)
            raise CDPError("timeout: %s" % method)
        if "error" in box:
            raise CDPError("%s: %s" % (method, box["error"].get("message")))
        return box.get("result", {})

    def _read_loop(self):
        try:
            while True:
                raw = self.ws.recv()
                if not raw:
                    break
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                if "id" in msg:
                    with self._pending_lock:
                        item = self._pending.pop(msg["id"], None)
                    if item:
                        ev, box = item
                        if "error" in msg:
                            box["error"] = msg["error"]
                        else:
                            box["result"] = msg.get("result", {})
                        ev.set()
                    continue
                if "method" in msg:
                    for cb in self.listeners:
                        try:
                            cb(msg["method"], msg.get("params", {}), msg.get("sessionId"))
                        except Exception:  # a bad listener must not kill the reader
                            LOG.exception("listener error on %s", msg["method"])
        except Exception as exc:
            if not self.closed:
                LOG.warning("CDP reader stopped: %s", exc)
        finally:
            self.closed = True
            with self._pending_lock:
                pending = list(self._pending.values())
                self._pending.clear()
            for ev, box in pending:
                box["error"] = {"message": "connection closed"}
                ev.set()

    def close(self):
        self.closed = True
        try:
            self.ws.close()
        except Exception:
            pass


# --------------------------------------------------------------------------
# Frame fan-out
# --------------------------------------------------------------------------
class Client:
    def __init__(self, ws):
        self.ws = ws
        self.q = queue.Queue(maxsize=4)
        self.alive = True
        self.send_lock = threading.Lock()

    def push(self, item):
        while True:
            try:
                self.q.put_nowait(item)
                return
            except queue.Full:
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass

    def send(self, item):
        with self.send_lock:
            if isinstance(item, str):
                self.ws.send(item)
            else:
                self.ws.send(item)

    def pump(self):
        while self.alive:
            try:
                item = self.q.get(timeout=1.0)
            except queue.Empty:
                continue
            try:
                self.send(item)
            except Exception:
                self.alive = False
                return


class FrameStore:
    """Latest JPEG plus a monotonically increasing seq for HTTP polling."""

    def __init__(self):
        self.lock = threading.Lock()
        self.seq = 0
        self.jpeg = None
        self.ts = 0.0

    def put(self, jpeg):
        with self.lock:
            self.seq += 1
            self.jpeg = jpeg
            self.ts = time.time()
            return self.seq

    def get(self, since):
        with self.lock:
            if self.jpeg is None or self.seq <= since:
                return None, self.seq
            return self.jpeg, self.seq


store = FrameStore()


class Hub:
    def __init__(self):
        self.clients = set()
        self.lock = threading.Lock()
        self.frames = 0
        self.screencast_frames = 0
        self.idle_frames = 0
        self.watchers = {}  # HTTP poll token -> last request time

    def add(self, ws):
        c = Client(ws)
        with self.lock:
            self.clients.add(c)
        threading.Thread(target=c.pump, daemon=True).start()
        return c

    def remove(self, c):
        c.alive = False
        with self.lock:
            self.clients.discard(c)

    def broadcast(self, item):
        with self.lock:
            clients = list(self.clients)
        for c in clients:
            c.push(item)

    def broadcast_frame(self, jpeg, source):
        store.put(jpeg)
        with self.lock:
            self.frames += 1
            if source == "screencast":
                self.screencast_frames += 1
            else:
                self.idle_frames += 1
            clients = list(self.clients)
        for c in clients:
            c.push(jpeg)

    def broadcast_json(self, obj):
        self.broadcast(json.dumps(obj))

    def touch_watcher(self, token):
        with self.lock:
            self.watchers[token] = time.time()

    def has_clients(self):
        now = time.time()
        with self.lock:
            for token, seen in list(self.watchers.items()):
                if now - seen > 5:
                    self.watchers.pop(token, None)
            return bool(self.clients) or bool(self.watchers)


hub = Hub()


# --------------------------------------------------------------------------
# Browser controller
# --------------------------------------------------------------------------
class Tab:
    def __init__(self, target_id, session_id, url="", title=""):
        self.target_id = target_id
        self.session_id = session_id
        self.url = url
        self.title = title
        self.last_frame = 0.0


class Browser:
    def __init__(self, cdp_port=9222, profile="/tmp/remote-browser-profile"):
        self.cdp_port = cdp_port
        self.profile = profile
        self.proc = None
        self.cdp = None
        self.tabs = {}
        self.tab_lock = threading.Lock()
        self.active = None
        self.select_lock = threading.Lock()
        self.quality = 70
        self.running = True
        self.live = {"url": "", "title": "", "canBack": False, "canForward": False}
        self.work = queue.Queue()
        self._attaching = {}  # target_id -> Event, set when attach finishes

    # -- process / connection ------------------------------------------------
    def _find_chrome(self):
        for p in CHROME_CANDIDATES:
            if os.path.isfile(p) and os.access(p, os.X_OK):
                return p
        raise RuntimeError("chrome-headless-shell not found in playwright cache")

    def _ping(self):
        try:
            with urllib.request.urlopen(
                    "http://127.0.0.1:%d/json/version" % self.cdp_port, timeout=1.5) as r:
                return json.loads(r.read().decode())
        except Exception:
            return None

    def start(self):
        ver = self._ping()
        if ver is None:
            os.makedirs(self.profile, exist_ok=True)
            chrome = self._find_chrome()
            args = [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--ignore-certificate-errors",
                "--allow-insecure-localhost",
                "--remote-allow-origins=*",
                "--remote-debugging-port=%d" % self.cdp_port,
                "--user-data-dir=" + self.profile,
                "--window-size=%d,%d" % (VIEW_W, VIEW_H),
                "--no-first-run",
                "--no-default-browser-check",
                "--password-store=basic",
                "--use-mock-keychain",
                "--disable-background-timer-throttling",
                "--disable-backgrounding-occluded-windows",
                "--disable-renderer-backgrounding",
                "--mute-audio",
                "about:blank",
            ]
            LOG.info("launching chromium on cdp port %d", self.cdp_port)
            self.proc = subprocess.Popen(
                args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True)
            atexit.register(self.stop)
            for _ in range(150):
                ver = self._ping()
                if ver:
                    break
                time.sleep(0.2)
            if not ver:
                raise RuntimeError("chromium did not open CDP port %d" % self.cdp_port)
        else:
            LOG.info("reusing chromium already on cdp port %d", self.cdp_port)

        self.cdp = CDP(ver["webSocketDebuggerUrl"])
        self.cdp.listeners.append(self._on_event)
        self.cdp.cmd("Target.setDiscoverTargets", {"discover": True})
        threading.Thread(target=self._worker_loop, daemon=True).start()
        threading.Thread(target=self._capture_loop, daemon=True).start()
        threading.Thread(target=self._status_loop, daemon=True).start()

        targets = [t for t in self._list_targets() if t.get("type") == "page"]
        if not targets:
            tid = self.cdp.cmd("Target.createTarget", {"url": "about:blank"})["targetId"]
        else:
            tid = targets[0]["id"]
        self.ensure_tab(tid)

    def stop(self):
        self.running = False
        if self.cdp:
            self.cdp.close()
        if self.proc:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except Exception:
                pass
            try:
                self.proc.wait(timeout=3)
            except Exception:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            self.proc = None

    def _list_targets(self):
        try:
            with urllib.request.urlopen(
                    "http://127.0.0.1:%d/json/list" % self.cdp_port, timeout=2) as r:
                return json.loads(r.read().decode())
        except Exception:
            return []

    # -- tabs ---------------------------------------------------------------
    def ensure_tab(self, target_id):
        with self.tab_lock:
            if target_id in self.tabs:
                return self.tabs[target_id]
            wait_ev = self._attaching.get(target_id)
            mine = wait_ev is None
            if mine:
                wait_ev = threading.Event()
                self._attaching[target_id] = wait_ev
        if not mine:  # someone else is attaching; wait for the result
            wait_ev.wait(15)
            with self.tab_lock:
                return self.tabs.get(target_id)
        tab = None
        try:
            info = next((t for t in self._list_targets() if t.get("id") == target_id), {})
            sid = self.cdp.cmd("Target.attachToTarget",
                               {"targetId": target_id, "flatten": True})["sessionId"]
            tab = Tab(target_id, sid, info.get("url", ""), info.get("title", ""))
            self.cdp.cmd("Page.enable", session_id=sid)
            self.cdp.cmd("Page.setLifecycleEventsEnabled", {"enabled": True},
                         session_id=sid)
            self.cdp.cmd("Emulation.setDeviceMetricsOverride", {
                "width": VIEW_W, "height": VIEW_H, "deviceScaleFactor": 1,
                "mobile": False,
            }, session_id=sid)
            with self.tab_lock:
                self.tabs[target_id] = tab
            LOG.info("attached tab %s", target_id[:8])
        except Exception as exc:
            LOG.warning("attach %s failed: %s", target_id[:8], exc)
            tab = None
        finally:
            with self.tab_lock:
                self._attaching.pop(target_id, None)
                wait_ev.set()
        if tab and self.active is None:
            self.select(target_id)
        return tab

    def new_tab(self, url="about:blank"):
        tid = self.cdp.cmd("Target.createTarget", {"url": url or "about:blank"})["targetId"]
        tab = None
        for _ in range(60):
            tab = self.ensure_tab(tid)
            if tab:
                break
            time.sleep(0.1)
        if tab:
            self.select(tid)
        return tid

    def close_tab(self, target_id=None):
        target_id = target_id or self.active
        if not target_id:
            return
        try:
            self.cdp.cmd("Target.closeTarget", {"targetId": target_id})
        except Exception as exc:
            LOG.info("close tab: %s", exc)
        with self.tab_lock:
            tab = self.tabs.pop(target_id, None)
        if self.active == target_id:
            self.active = None
            with self.tab_lock:
                rest = list(self.tabs)
            if rest:
                self.select(rest[0])
            else:
                self.new_tab()
        self._push_status()

    def select(self, target_id):
        with self.select_lock:
            with self.tab_lock:
                tab = self.tabs.get(target_id)
                old = self.tabs.get(self.active) if self.active else None
            if not tab:
                return
            if self.active == target_id:
                return
            if old:
                try:
                    self.cdp.cmd("Page.stopScreencast", session_id=old.session_id,
                                 timeout=5)
                except Exception:
                    pass
            self.active = target_id
            try:
                self.cdp.cmd("Page.bringToFront", session_id=tab.session_id, timeout=5)
            except Exception:
                pass
            self._start_screencast(tab)
            tab.last_frame = time.time()
        self._push_status()

    def _start_screencast(self, tab):
        try:
            self.cdp.cmd("Page.startScreencast", {
                "format": "jpeg",
                "quality": self.quality,
                "maxWidth": VIEW_W,
                "maxHeight": VIEW_H,
                "everyNthFrame": 1,
            }, session_id=tab.session_id, timeout=10)
        except Exception as exc:
            LOG.warning("startScreencast failed: %s", exc)

    def set_quality(self, q):
        q = max(20, min(95, int(q)))
        if q == self.quality:
            return
        self.quality = q
        with self.tab_lock:
            tab = self.tabs.get(self.active) if self.active else None
        if tab:
            try:
                self.cdp.cmd("Page.stopScreencast", session_id=tab.session_id, timeout=5)
            except Exception:
                pass
            self._start_screencast(tab)

    def _worker_loop(self):
        while self.running:
            try:
                kind, arg = self.work.get(timeout=1.0)
            except queue.Empty:
                continue
            try:
                if kind == "ensure_tab":
                    self.ensure_tab(arg)
            except Exception:
                LOG.exception("worker error")

    # -- events -------------------------------------------------------------
    def _on_event(self, method, params, session_id):
        if method == "Page.screencastFrame" and session_id:
            with self.tab_lock:
                tab = next((t for t in self.tabs.values()
                            if t.session_id == session_id), None)
            if tab is None:
                return
            tab.last_frame = time.time()
            if tab.target_id != self.active:
                return
            try:
                jpeg = base64.b64decode(params["data"])
            except Exception:
                return
            hub.broadcast_frame(jpeg, "screencast")
            # Ack without blocking the reader thread.
            self.cdp.fire("Page.screencastFrameAck",
                          {"sessionId": params["sessionId"]}, session_id=session_id)
        elif method == "Page.frameNavigated":
            frame = params.get("frame", {})
            if frame.get("parentId"):
                return
            with self.tab_lock:
                tab = next((t for t in self.tabs.values()
                            if t.session_id == session_id), None)
                if tab:
                    tab.url = frame.get("url", tab.url)
                    if frame.get("url", "").startswith("data:"):
                        tab.title = "data:"
        elif method in ("Target.targetCreated", "Target.targetInfoChanged"):
            info = params.get("targetInfo", {})
            if info.get("type") != "page":
                return
            tid = info.get("targetId")
            with self.tab_lock:
                known = tid in self.tabs
                if known:
                    tab = self.tabs[tid]
                    tab.url = info.get("url", tab.url)
                    tab.title = info.get("title", tab.title)
                else:
                    pending = tid not in self._attaching
            if not known and pending:
                self.work.put(("ensure_tab", tid))
        elif method == "Target.targetDestroyed":
            tid = params.get("targetId")
            with self.tab_lock:
                gone = self.tabs.pop(tid, None)
                wait_ev = self._attaching.pop(tid, None)
            if wait_ev:
                wait_ev.set()
            if gone and self.active == tid:
                self.active = None
                with self.tab_lock:
                    rest = list(self.tabs)
                if rest:
                    threading.Thread(target=self.select, args=(rest[0],),
                                     daemon=True).start()

    # -- navigation / status ------------------------------------------------
    def navigate(self, url):
        tab = self._active_tab()
        if not tab:
            return
        self.cdp.cmd("Page.navigate", {"url": normalize_url(url)},
                     session_id=tab.session_id)
        self._push_status()

    def go_back(self):
        self._history(-1)

    def go_forward(self):
        self._history(1)

    def _history(self, delta):
        tab = self._active_tab()
        if not tab:
            return
        hist = self.cdp.cmd("Page.getNavigationHistory", session_id=tab.session_id)
        idx = hist.get("currentIndex", 0) + delta
        entries = hist.get("entries", [])
        if 0 <= idx < len(entries):
            self.cdp.cmd("Page.navigateToHistoryEntry",
                         {"entryId": entries[idx]["id"]}, session_id=tab.session_id)
            self._push_status()

    def reload(self):
        tab = self._active_tab()
        if tab:
            self.cdp.cmd("Page.reload", {"ignoreCache": True}, session_id=tab.session_id)

    def evaluate(self, expression, session_id=None, timeout=10):
        tab = self._active_tab() if session_id is None else None
        sid = session_id or (tab.session_id if tab else None)
        if not sid:
            return None
        r = self.cdp.cmd("Runtime.evaluate", {
            "expression": expression, "returnByValue": True, "awaitPromise": True,
        }, session_id=sid, timeout=timeout)
        return r.get("result", {}).get("value")

    def _active_tab(self):
        with self.tab_lock:
            return self.tabs.get(self.active) if self.active else None

    def status(self):
        """Cheap snapshot; CDP polling happens in the background refresh thread."""
        tab = self._active_tab()
        live = self.live
        data = {
            "url": (tab.url if tab else "") or live.get("url", ""),
            "title": (tab.title if tab else "") or live.get("title", ""),
            "frames": hub.frames,
            "screencastFrames": hub.screencast_frames,
            "idleFrames": hub.idle_frames,
            "quality": self.quality,
            "active": tab.target_id if tab else None,
            "canBack": live.get("canBack", False),
            "canForward": live.get("canForward", False),
            "tabs": [],
        }
        with self.tab_lock:
            tabs = list(self.tabs.values())
        data["tabs"] = [{
            "id": t.target_id, "title": t.title or t.url or "新标签页",
            "url": t.url, "active": t.target_id == self.active,
        } for t in tabs]
        return data

    def _refresh_live(self, tab):
        """Update url/title/history caches with short timeouts; never blocks status()."""
        try:
            hist = self.cdp.cmd("Page.getNavigationHistory",
                                session_id=tab.session_id, timeout=1.5)
            idx = hist.get("currentIndex", 0)
            entries = hist.get("entries", [])
            self.live["canBack"] = idx > 0
            self.live["canForward"] = idx < len(entries) - 1
            if 0 <= idx < len(entries):
                self.live["url"] = entries[idx].get("url") or self.live["url"]
        except Exception:
            pass
        try:
            info = self.evaluate(
                "JSON.stringify({url:location.href,title:document.title})",
                timeout=1.5)
            if info:
                info = json.loads(info)
                tab.url = info.get("url") or tab.url
                tab.title = info.get("title") or tab.title
                self.live["url"] = tab.url
                self.live["title"] = tab.title
        except Exception:
            pass

    def _push_status(self):
        try:
            hub.broadcast_json({"t": "status", "status": self.status()})
        except Exception:
            LOG.exception("status push failed")

    def _status_loop(self):
        while self.running:
            time.sleep(1.0)
            tab = self._active_tab()
            if tab:
                self._refresh_live(tab)
            if hub.has_clients():
                self._push_status()

    def _capture_loop(self):
        """Screencast is change-driven; keep an idle page visually fresh."""
        while self.running:
            time.sleep(0.2)
            if not hub.has_clients():
                continue
            tab = self._active_tab()
            if not tab:
                continue
            if time.time() - tab.last_frame < 0.45:
                continue
            try:
                r = self.cdp.cmd("Page.captureScreenshot",
                                 {"format": "jpeg", "quality": self.quality,
                                  "captureBeyondViewport": False},
                                 session_id=tab.session_id, timeout=5)
                tab.last_frame = time.time()
                hub.broadcast_frame(base64.b64decode(r["data"]), "idle")
            except Exception:
                time.sleep(0.5)

    # -- input --------------------------------------------------------------
    def mouse(self, p):
        tab = self._active_tab()
        if not tab:
            return
        typ = p.get("type")
        params = {
            "type": typ,
            "x": float(p.get("x", 0)),
            "y": float(p.get("y", 0)),
            "button": p.get("button", "none"),
            "buttons": int(p.get("buttons", 0)),
            "clickCount": int(p.get("clickCount", 1 if typ in ("mousePressed", "mouseReleased") else 0)),
            "modifiers": int(p.get("modifiers", 0)),
        }
        self.cdp.cmd("Input.dispatchMouseEvent", params, session_id=tab.session_id,
                     timeout=10)

    def wheel(self, p):
        tab = self._active_tab()
        if not tab:
            return
        self.cdp.cmd("Input.dispatchMouseEvent", {
            "type": "mouseWheel",
            "x": float(p.get("x", 0)),
            "y": float(p.get("y", 0)),
            "deltaX": float(p.get("dx", 0)),
            "deltaY": float(p.get("dy", 0)),
            "modifiers": int(p.get("modifiers", 0)),
        }, session_id=tab.session_id, timeout=10)

    def key(self, p):
        tab = self._active_tab()
        if not tab:
            return
        ev = p.get("event") or {}
        typ = ev.get("type", "keyDown")
        text = ev.get("text", "")
        params = {
            "type": typ,
            "key": ev.get("key", ""),
            "code": ev.get("code", ""),
            "windowsVirtualKeyCode": int(ev.get("keyCode", 0) or 0),
            "nativeVirtualKeyCode": int(ev.get("keyCode", 0) or 0),
            "modifiers": int(ev.get("modifiers", 0)),
            "autoRepeat": bool(ev.get("autoRepeat", False)),
            "isKeypad": bool(ev.get("isKeypad", False)),
        }
        if text:
            params["text"] = text
            params["unmodifiedText"] = text
        self.cdp.cmd("Input.dispatchKeyEvent", params, session_id=tab.session_id,
                     timeout=10)

    def insert_text(self, text):
        tab = self._active_tab()
        if not tab or not text:
            return
        self.cdp.cmd("Input.insertText", {"text": text}, session_id=tab.session_id,
                     timeout=10)

    # -- HTTP fallback input (/api/input) -----------------------------------
    def input_event(self, p):
        typ = (p.get("type") or "").lower()
        if typ in ("click", "tap"):
            self.click(p)
        elif typ in ("move", "mousemove"):
            self.mouse({"type": "mouseMoved", "x": p.get("x", 0),
                        "y": p.get("y", 0), "buttons": p.get("buttons", 0),
                        "modifiers": p.get("modifiers", 0)})
        elif typ in ("down", "mousedown"):
            self.mouse({"type": "mousePressed", "x": p.get("x", 0),
                        "y": p.get("y", 0), "button": p.get("button", "left"),
                        "buttons": button_mask(p.get("button")),
                        "clickCount": p.get("clickCount", 1),
                        "modifiers": p.get("modifiers", 0)})
        elif typ in ("up", "mouseup"):
            self.mouse({"type": "mouseReleased", "x": p.get("x", 0),
                        "y": p.get("y", 0), "button": p.get("button", "left"),
                        "buttons": 0, "clickCount": p.get("clickCount", 1),
                        "modifiers": p.get("modifiers", 0)})
        elif typ == "wheel":
            self.wheel({"x": p.get("x", 0), "y": p.get("y", 0),
                        "dx": p.get("dx", p.get("deltaX", 0)),
                        "dy": p.get("dy", p.get("deltaY", 0)),
                        "modifiers": p.get("modifiers", 0)})
        elif typ == "key":
            if "event" in p:
                self.key(p)
            else:
                self.key({"event": {
                    "type": p.get("eventType") or "keyDown",
                    "key": p.get("key", ""), "code": p.get("code", ""),
                    "keyCode": p.get("keyCode") or p.get("windowsVirtualKeyCode") or 0,
                    "text": p.get("text", ""),
                    "modifiers": p.get("modifiers", 0),
                }})
        elif typ == "text":
            self.insert_text(p.get("text", ""))
        elif typ == "nav":
            self.navigate(p.get("url", ""))
        elif typ == "back":
            self.go_back()
        elif typ == "forward":
            self.go_forward()
        elif typ == "reload":
            self.reload()
        elif typ == "tab_new":
            self.new_tab(p.get("url") or "about:blank")
        elif typ == "tab_close":
            self.close_tab(p.get("id"))
        elif typ == "tab_activate":
            self.select(p.get("id"))
        elif typ == "quality":
            self.set_quality(p.get("quality", 70))
        else:
            raise ValueError("unknown input type: %r" % typ)

    def click(self, p):
        tab = self._active_tab()
        if not tab:
            return
        button = p.get("button")
        if button not in ("left", "right", "middle"):
            button = "left"
        base = {
            "x": float(p.get("x", 0)),
            "y": float(p.get("y", 0)),
            "button": button,
            "clickCount": int(p.get("clickCount", 1) or 1),
            "modifiers": int(p.get("modifiers", 0)),
        }
        self.cdp.cmd("Input.dispatchMouseEvent",
                     dict(base, type="mousePressed", buttons=button_mask(button)),
                     session_id=tab.session_id, timeout=10)
        self.cdp.cmd("Input.dispatchMouseEvent",
                     dict(base, type="mouseReleased", buttons=0),
                     session_id=tab.session_id, timeout=10)


_BUTTON_MASK = {"left": 1, "right": 2, "middle": 4}


def button_mask(button):
    return _BUTTON_MASK.get(button or "left", 1)


def normalize_url(raw):
    raw = (raw or "").strip()
    if not raw:
        return "about:blank"
    if raw.startswith(("http://", "https://", "file://", "about:", "data:",
                       "chrome://", "view-source:")):
        return raw
    host = raw.split("/")[0]
    if "." in host and " " not in raw:
        return "https://" + raw
    return "https://www.bing.com/search?q=" + urllib.parse.quote(raw)


browser = Browser()


# --------------------------------------------------------------------------
# HTTP / WebSocket routes
# --------------------------------------------------------------------------
@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/api/status")
def api_status():
    return jsonify(browser.status())


@app.post("/api/goto")
def api_goto():
    data = request.get_json(silent=True) or {}
    browser.navigate(data.get("url", ""))
    return jsonify({"ok": True})


@app.post("/api/quality")
def api_quality():
    data = request.get_json(silent=True) or {}
    browser.set_quality(data.get("quality", 70))
    return jsonify({"ok": True, "quality": browser.quality})


@app.get("/api/frame")
def api_frame():
    """HTTP fallback for gateways that break WebSocket upgrades."""
    since = request.args.get("since", default=0, type=int) or 0
    token = (request.args.get("sid")
             or request.headers.get("X-Forwarded-For")
             or request.remote_addr or "anon")
    hub.touch_watcher(token)
    jpeg, seq = store.get(since)
    resp = jsonify({
        "seq": seq,
        "jpeg": base64.b64encode(jpeg).decode("ascii") if jpeg else None,
        "status": browser.status(),
    })
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.post("/api/input")
def api_input():
    data = request.get_json(silent=True) or {}
    try:
        browser.input_event(data)
    except Exception as exc:
        LOG.info("input %s failed: %s", data.get("type"), exc)
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True})


@app.get("/diag")
def diag():
    return send_from_directory(STATIC, "diag.html")


def handle_client_message(client, msg):
    t = msg.get("t")
    if t == "nav":
        browser.navigate(msg.get("url", ""))
    elif t == "back":
        browser.go_back()
    elif t == "forward":
        browser.go_forward()
    elif t == "reload":
        browser.reload()
    elif t == "tab_new":
        browser.new_tab(msg.get("url") or "about:blank")
    elif t == "tab_close":
        browser.close_tab(msg.get("id"))
    elif t == "tab_activate":
        browser.select(msg.get("id"))
    elif t == "mouse":
        browser.mouse(msg)
    elif t == "wheel":
        browser.wheel(msg)
    elif t == "key":
        browser.key(msg)
    elif t == "text":
        browser.insert_text(msg.get("text", ""))
    elif t == "quality":
        browser.set_quality(msg.get("q", 70))
    elif t == "hello":
        client.push(json.dumps({"t": "status", "status": browser.status()}))


@sock.route("/ws")
def ws_route(ws):
    client = hub.add(ws)
    client.push(json.dumps({"t": "status", "status": browser.status()}))
    try:
        while True:
            raw = ws.receive()
            if raw is None:
                break
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            try:
                handle_client_message(client, msg)
            except Exception as exc:
                LOG.info("command %s failed: %s", msg.get("t"), exc)
                client.push(json.dumps({"t": "error", "msg": str(exc)}))
    finally:
        hub.remove(client)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="::")
    ap.add_argument("--port", type=int, default=9020)
    ap.add_argument("--cdp-port", type=int, default=9222)
    ap.add_argument("--profile", default="/tmp/remote-browser-profile")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    browser.cdp_port = args.cdp_port
    browser.profile = args.profile
    def _shutdown(*_):
        browser.stop()
        os._exit(0)
    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    browser.start()
    LOG.info("serving on http://[%s]:%d", args.host, args.port)
    app.run(host=args.host, port=args.port, threaded=True, debug=False,
            use_reloader=False)


if __name__ == "__main__":
    main()