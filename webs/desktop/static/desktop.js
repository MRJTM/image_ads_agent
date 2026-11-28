/* 网页桌面：窗口管理 + 轻量终端 + 系统面板。无外部依赖。 */
(function () {
  "use strict";

  var desktop = document.getElementById("desktop");
  var windowsEl = document.getElementById("windows");
  var iconsEl = document.getElementById("icons");
  var tasksEl = document.getElementById("tasks");
  var startBtn = document.getElementById("start-btn");
  var startMenu = document.getElementById("start-menu");
  var startList = document.getElementById("start-list");
  var clockEl = document.getElementById("clock");

  var state = { apps: [], wins: new Map(), z: 10, seq: 0, focused: null, selected: null };

  function mk(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }

  /* 内联 SVG 图标：本机没有 emoji 字体，避免豆腐块；不依赖 CDN。 */
  var ICON_SVG = {
    browser: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="4" ry="9"/><path d="M3.2 9h17.6M3.2 15h17.6"/></svg>',
    viz: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><rect x="3.5" y="4" width="17" height="16" rx="2.5"/><path d="M7.5 16.5v-4M12 16.5V8M16.5 16.5v-6"/></svg>',
    term: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4.5" width="18" height="15" rx="2.5"/><path d="M7 9.5l3 2.5-3 2.5M12.5 15H17"/></svg>',
    sys: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M3.5 19.5h17"/><path d="M4 15l4-5 3.5 3L16 6l4 4"/><circle cx="8" cy="10" r="1.2" fill="currentColor" stroke="none"/><circle cx="12.5" cy="13" r="1.2" fill="currentColor" stroke="none"/><circle cx="16" cy="6" r="1.2" fill="currentColor" stroke="none"/></svg>'
  };

  function iconNode(app, extra) {
    var span = mk("span", "glyph" + (extra ? " " + extra : ""));
    if (ICON_SVG[app.id]) {
      span.innerHTML = ICON_SVG[app.id];
      span.dataset.emoji = app.icon;
    } else {
      span.textContent = app.icon;
    }
    return span;
  }

  function getJSON(url) {
    return fetch(url, { cache: "no-store" }).then(function (r) {
      if (!r.ok) throw new Error(url + " -> " + r.status);
      return r.json();
    });
  }

  function fallbackApps() {
    var h = location.hostname;
    if (h.indexOf(":") >= 0) h = "[" + h + "]";
    return [
      { id: "browser", name: "浏览器", icon: "🌐", type: "iframe", url: "http://" + h + ":9004/", desc: "真实 Chromium，可登录" },
      { id: "viz", name: "可视化", icon: "📊", type: "iframe", url: "http://" + h + ":9003/rollout_viz/run_20261121T215526/", desc: "rollout 可视化" },
      { id: "term", name: "终端", icon: "⌨️", type: "terminal", url: "", desc: "bash 终端（pty）" },
      { id: "sys", name: "系统", icon: "📈", type: "system", url: "", desc: "GPU / 磁盘 / 负载" }
    ];
  }

  /* ------------------------------ 图标 / 开始菜单 ------------------------------ */

  function renderIcons() {
    iconsEl.innerHTML = "";
    state.apps.forEach(function (app) {
      var icon = mk("div", "icon");
      icon.dataset.app = app.id;
      icon.title = app.desc || app.name;
      icon.appendChild(iconNode(app));
      icon.appendChild(mk("div", "label", app.name));
      icon.addEventListener("click", function (e) {
        e.stopPropagation();
        selectIcon(icon);
      });
      icon.addEventListener("dblclick", function (e) {
        e.stopPropagation();
        openApp(app);
      });
      iconsEl.appendChild(icon);
    });
  }

  function selectIcon(icon) {
    if (state.selected) state.selected.classList.remove("selected");
    state.selected = icon;
    if (icon) icon.classList.add("selected");
  }

  function renderStartMenu() {
    startList.innerHTML = "";
    state.apps.forEach(function (app) {
      var b = mk("button", "start-item");
      b.type = "button";
      b.appendChild(iconNode(app));
      var meta = mk("span", "meta");
      meta.appendChild(mk("b", null, app.name));
      meta.appendChild(mk("small", null, app.desc || ""));
      b.appendChild(meta);
      b.addEventListener("click", function (e) {
        e.stopPropagation();
        hideStartMenu();
        openApp(app);
      });
      startList.appendChild(b);
    });
  }

  function toggleStartMenu() {
    startMenu.classList.toggle("hidden");
    startBtn.classList.toggle("open", !startMenu.classList.contains("hidden"));
  }
  function hideStartMenu() {
    startMenu.classList.add("hidden");
    startBtn.classList.remove("open");
  }

  /* --------------------------------- 窗口管理 --------------------------------- */

  function nextRect(app) {
    var dw = desktop.clientWidth;
    var dh = desktop.clientHeight;
    var sizes = { browser: [1120, 740], viz: [1040, 720], term: [860, 540], sys: [560, 620] };
    var sz = sizes[app.id] || [820, 560];
    var w = Math.min(sz[0], Math.max(360, dw - 40));
    var h = Math.min(sz[1], Math.max(240, dh - 40));
    var n = state.seq % 6;
    return {
      left: Math.min(110 + n * 26, Math.max(8, dw - w - 16)),
      top: Math.min(40 + n * 22, Math.max(8, dh - h - 16)),
      width: w,
      height: h
    };
  }

  function openApp(app) {
    var existing = null;
    state.wins.forEach(function (rec) {
      if (rec.app.id === app.id) existing = rec;
    });
    if (existing) {
      restoreWin(existing);
      focusWin(existing);
      return existing;
    }

    var id = "win-" + ++state.seq;
    var rect = nextRect(app);
    var w = mk("div", "win");
    w.id = id;
    w.style.left = rect.left + "px";
    w.style.top = rect.top + "px";
    w.style.width = rect.width + "px";
    w.style.height = rect.height + "px";
    w.style.zIndex = ++state.z;

    var tb = mk("div", "win-titlebar");
    tb.appendChild(iconNode(app, "win-icon"));
    tb.appendChild(mk("span", "win-title", app.name));
    var actions = mk("div", "win-actions");
    ["min", "max", "close"].forEach(function (a) {
      var b = mk("button", null, a === "min" ? "—" : a === "max" ? "□" : "×");
      b.type = "button";
      b.dataset.a = a;
      b.title = a === "min" ? "最小化" : a === "max" ? "最大化" : "关闭";
      actions.appendChild(b);
    });
    tb.appendChild(actions);

    var body = mk("div", "win-body");
    w.appendChild(tb);
    w.appendChild(body);
    windowsEl.appendChild(w);

    var rec = {
      id: id, app: app, el: w, body: body, term: null,
      maximized: false, prevRect: null, taskBtn: null, timers: [], sysEl: null
    };
    state.wins.set(id, rec);

    w.addEventListener("pointerdown", function () { focusWin(rec); }, true);
    tb.addEventListener("dblclick", function (e) {
      if (!e.target.closest("button")) toggleMax(rec);
    });
    actions.addEventListener("click", function (e) {
      var a = e.target.closest("button") && e.target.closest("button").dataset.a;
      if (a === "min") minimizeWin(rec);
      else if (a === "max") toggleMax(rec);
      else if (a === "close") closeWin(rec);
    });
    bindDrag(rec, tb);

    mountApp(rec, app);
    focusWin(rec);
    syncTasks();
    return rec;
  }

  function bindDrag(rec, tb) {
    tb.addEventListener("pointerdown", function (e) {
      if (e.button !== 0 || e.target.closest("button")) return;
      focusWin(rec);
      var w = rec.el;
      var startX = e.clientX, startY = e.clientY;
      var left = parseFloat(w.style.left) || 0, top = parseFloat(w.style.top) || 0;
      try { tb.setPointerCapture(e.pointerId); } catch (_) {}
      function move(ev) {
        var l = left + ev.clientX - startX;
        var t = top + ev.clientY - startY;
        l = Math.max(-w.offsetWidth + 120, Math.min(l, desktop.clientWidth - 80));
        t = Math.max(0, Math.min(t, desktop.clientHeight - 40));
        w.style.left = l + "px";
        w.style.top = t + "px";
      }
      function up() {
        tb.removeEventListener("pointermove", move);
        tb.removeEventListener("pointerup", up);
        tb.removeEventListener("pointercancel", up);
      }
      tb.addEventListener("pointermove", move);
      tb.addEventListener("pointerup", up);
      tb.addEventListener("pointercancel", up);
    });
  }

  function toggleMax(rec) {
    if (rec.maximized) {
      var p = rec.prevRect || nextRect(rec.app);
      rec.el.classList.remove("maximized");
      rec.el.style.left = p.left + "px";
      rec.el.style.top = p.top + "px";
      rec.el.style.width = p.width + "px";
      rec.el.style.height = p.height + "px";
      rec.maximized = false;
    } else {
      rec.prevRect = {
        left: parseFloat(rec.el.style.left) || 0,
        top: parseFloat(rec.el.style.top) || 0,
        width: rec.el.offsetWidth,
        height: rec.el.offsetHeight
      };
      rec.el.classList.add("maximized");
      rec.maximized = true;
    }
    if (rec.term) rec.term.fit();
  }

  function minimizeWin(rec) {
    rec.el.classList.add("minimized");
    if (state.focused === rec.id) state.focused = null;
    syncTasks();
  }

  function restoreWin(rec) {
    rec.el.classList.remove("minimized");
  }

  function closeWin(rec) {
    if (rec.term) rec.term.close();
    rec.timers.forEach(function (t) { clearInterval(t); });
    rec.el.remove();
    if (rec.taskBtn) rec.taskBtn.remove();
    state.wins.delete(rec.id);
    if (state.focused === rec.id) {
      state.focused = null;
      var top = null;
      state.wins.forEach(function (r) {
        if (r.el.classList.contains("minimized")) return;
        if (!top || parseInt(r.el.style.zIndex, 10) > parseInt(top.el.style.zIndex, 10)) top = r;
      });
      if (top) focusWin(top);
    }
    syncTasks();
  }

  function focusWin(rec) {
    state.wins.forEach(function (r) {
      r.el.classList.toggle("focused", r === rec);
      if (r.taskBtn) r.taskBtn.classList.toggle("active", r === rec);
    });
    rec.el.style.zIndex = ++state.z;
    state.focused = rec.id;
    restoreWin(rec);
    if (rec.term) rec.term.focus();
  }

  function syncTasks() {
    tasksEl.innerHTML = "";
    state.wins.forEach(function (rec) {
      var b = mk("button", "task-btn");
      b.type = "button";
      b.appendChild(iconNode(rec.app));
      b.appendChild(mk("span", null, rec.app.name));
      b.title = rec.app.name;
      if (state.focused === rec.id && !rec.el.classList.contains("minimized")) b.classList.add("active");
      b.addEventListener("click", function () {
        if (state.focused === rec.id && !rec.el.classList.contains("minimized")) {
          minimizeWin(rec);
        } else {
          restoreWin(rec);
          focusWin(rec);
        }
      });
      rec.taskBtn = b;
      tasksEl.appendChild(b);
    });
  }

  /* --------------------------------- 应用内容 --------------------------------- */

  function mountApp(rec, app) {
    if (app.type === "iframe") return mountIframe(rec, app);
    if (app.type === "terminal") return mountTerminal(rec);
    if (app.type === "system") return mountSystem(rec);
    rec.body.appendChild(mk("div", "muted", "未知应用类型: " + app.type));
  }

  function mountIframe(rec, app) {
    var f = document.createElement("iframe");
    f.title = app.name;
    f.setAttribute("allow", "clipboard-read; clipboard-write; fullscreen");
    var url = app.url;
    try {
      var u = new URL(url, location.href);
      if (location.protocol === "https:" && u.protocol === "http:") u.protocol = "https:";
      url = u.toString();
    } catch (_) {}
    f.src = url;
    rec.iframe = f;
    rec.body.appendChild(f);
  }

  function mountTerminal(rec) {
    rec.term = new Terminal(rec.body);
  }

  function mountSystem(rec) {
    var root = mk("div", "sys");
    rec.body.appendChild(root);
    rec.sysEl = root;
    var tick = function () { refreshSys(rec); };
    tick();
    rec.timers.push(setInterval(tick, 2000));
  }

  function fmtUptime(sec) {
    if (sec == null) return "—";
    var d = Math.floor(sec / 86400);
    var h = Math.floor((sec % 86400) / 3600);
    var m = Math.floor((sec % 3600) / 60);
    return (d ? d + " 天 " : "") + h + " 小时 " + m + " 分";
  }

  function row(k, v) {
    var d = mk("div", "row");
    d.appendChild(mk("span", null, k));
    d.appendChild(mk("span", null, v));
    return d;
  }

  function refreshSys(rec) {
    getJSON("/api/sys").then(function (d) {
      var root = rec.sysEl;
      if (!root || !document.body.contains(root)) return;
      root.innerHTML = "";
      root.appendChild(mk("h3", null, "本机"));
      root.appendChild(row("主机名", d.hostname || "—"));
      root.appendChild(row("时间", (d.time || "").replace("T", " ").replace(/[+-]\d\d:\d\d$/, "")));
      root.appendChild(row("运行时长", fmtUptime(d.uptime_sec)));
      root.appendChild(row("负载 1/5/15", d.load
        ? d.load.map(function (x) { return x.toFixed(2); }).join(" / ") + "  ·  " + d.cpu_count + " 核"
        : "—"));

      root.appendChild(mk("h3", null, "GPU"));
      if (d.gpu && d.gpu.length) {
        d.gpu.forEach(function (g) {
          var card = mk("div", "gpu-card");
          card.appendChild(mk("div", "gname", g.name));
          var util = parseInt(g.util, 10);
          if (isNaN(util)) util = 0;
          var meter = mk("div", "meter");
          var bar = mk("i");
          bar.style.width = Math.max(0, Math.min(100, util)) + "%";
          meter.appendChild(bar);
          card.appendChild(row("利用率", g.util));
          card.appendChild(meter);
          card.appendChild(row("显存已用", g.mem_used));
          root.appendChild(card);
        });
      } else {
        root.appendChild(mk("div", "muted", "无 GPU 或 nvidia-smi 不可用"));
      }

      root.appendChild(mk("h3", null, "磁盘"));
      if (d.disks && d.disks.length) {
        d.disks.forEach(function (k) {
          var m = mk("div", "meter");
          var bar = mk("i");
          bar.style.width = Math.max(0, Math.min(100, k.used_pct || 0)) + "%";
          m.appendChild(bar);
          root.appendChild(row(k.path, k.used_gb + " / " + k.total_gb + " GB (" + k.used_pct + "%)"));
          root.appendChild(m);
        });
      } else {
        root.appendChild(mk("div", "muted", "—"));
      }
    }).catch(function () {
      var root = rec.sysEl;
      if (root) {
        root.innerHTML = "";
        root.appendChild(mk("div", "muted", "无法读取 /api/sys"));
      }
    });
  }

  /* ---------------------------------- 终端 ---------------------------------- */

  function Terminal(root) {
    this.root = root;
    this.wrap = mk("div", "term-wrap");
    this.pre = mk("pre", "term-pre");
    this.pre.tabIndex = 0;
    this.wrap.appendChild(this.pre);
    this.input = document.createElement("textarea");
    this.input.className = "term-input";
    this.input.autocapitalize = "off";
    this.input.autocomplete = "off";
    this.input.spellcheck = false;
    this.input.setAttribute("aria-label", "terminal input");
    this.wrap.appendChild(this.input);
    this.status = mk("div", "term-status", "连接中…");
    root.appendChild(this.wrap);
    root.appendChild(this.status);

    this.measure = mk("span", "term-measure", new Array(101).join("M"));
    document.body.appendChild(this.measure);

    this.lines = [[]];
    this.row = 0;
    this.col = 0;
    this.maxLines = 4000;
    this.pending = "";
    this.wrapPending = false;
    this.raf = 0;
    this.cols = 80;
    this.rows = 24;
    this.sentSize = false;
    this.ws = null;
    this.decoder = new TextDecoder("utf-8");
    this.charW = 8;
    this.lineH = 17.7;
    this.closed = false;

    this.bindInput();
    this.connect();
    var self = this;
    this.ro = new ResizeObserver(function () { self.fit(); });
    this.ro.observe(root);
    requestAnimationFrame(function () { self.measureCell(); self.fit(); });
    setTimeout(function () { self.measureCell(); self.fit(); }, 250);
  }

  Terminal.prototype.measureCell = function () {
    var cs = getComputedStyle(this.pre);
    this.measure.style.font = cs.font;
    this.measure.style.letterSpacing = cs.letterSpacing;
    var rect = this.measure.getBoundingClientRect();
    if (rect.width > 0) this.charW = rect.width / 100;
    this.lineH = parseFloat(cs.lineHeight) || parseFloat(cs.fontSize) * 1.36;
  };

  Terminal.prototype.fit = function () {
    var w = this.pre.clientWidth - 19;
    var h = this.pre.clientHeight - 16;
    if (w <= 0 || h <= 0) return;
    var cols = Math.max(20, Math.floor(w / this.charW));
    var rows = Math.max(6, Math.floor(h / this.lineH));
    if (cols !== this.cols || rows !== this.rows || !this.sentSize) {
      this.cols = cols;
      this.rows = rows;
      this.wrap.dataset.cols = String(cols);
      this.wrap.dataset.rows = String(rows);
      this.sentSize = this.send({ t: "resize", cols: cols, rows: rows });
    }
  };

  Terminal.prototype.connect = function () {
    var proto = location.protocol === "https:" ? "wss:" : "ws:";
    var self = this;
    var ws;
    try {
      ws = new WebSocket(proto + "//" + location.host + "/ws/term");
    } catch (e) {
      this.setStatus("连接失败", "bad");
      return;
    }
    ws.binaryType = "arraybuffer";
    this.ws = ws;

    ws.onopen = function () {
      self.setStatus("已连接", "ok");
      self.sentSize = false;
      self.fit();
      self.focus();
    };
    ws.onmessage = function (ev) {
      if (typeof ev.data === "string") {
        try {
          var m = JSON.parse(ev.data);
          if (m && m.t === "ready") return;
        } catch (_) {}
        self.feed(ev.data);
        return;
      }
      self.feed(self.decoder.decode(new Uint8Array(ev.data), { stream: true }));
    };
    ws.onclose = function () {
      if (self.closed) return;
      self.setStatus("已断开", "bad");
      self.feed("\r\n[连接已断开，关闭并重开终端窗口可重连]\r\n");
    };
    ws.onerror = function () {
      self.setStatus("连接错误", "bad");
    };
  };

  Terminal.prototype.setStatus = function (text, cls) {
    this.status.textContent = text;
    this.status.className = "term-status " + (cls || "");
  };

  Terminal.prototype.send = function (obj) {
    if (this.ws && this.ws.readyState === 1) {
      try {
        this.ws.send(JSON.stringify(obj));
        return true;
      } catch (_) {}
    }
    return false;
  };

  Terminal.prototype.sendText = function (str) {
    var bytes = new TextEncoder().encode(str);
    var bin = "";
    for (var i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
    this.send({ t: "in", d: btoa(bin) });
  };

  Terminal.prototype.focus = function () {
    try { this.input.focus({ preventScroll: true }); } catch (_) { this.input.focus(); }
  };

  Terminal.prototype.bindInput = function () {
    var self = this;
    var input = this.input;

    this.pre.addEventListener("mousedown", function (e) {
      e.preventDefault();
      self.focus();
    });
    this.wrap.addEventListener("mousedown", function (e) {
      if (e.target === self.wrap) {
        e.preventDefault();
        self.focus();
      }
    });
    input.addEventListener("blur", function () { input.value = ""; });

    input.addEventListener("keydown", function (e) {
      if (e.isComposing) return;
      var seq = null;
      var k = e.key;

      if (e.ctrlKey && !e.altKey && !e.metaKey) {
        if (k.length === 1) {
          var code = k.toUpperCase().charCodeAt(0);
          if (code >= 64 && code <= 95) seq = String.fromCharCode(code - 64);
          else if (k === " ") seq = "\x00";
        }
      } else if (e.altKey && !e.ctrlKey && !e.metaKey) {
        if (k.length === 1) seq = "\x1b" + k;
      }

      if (seq === null) {
        switch (k) {
          case "Enter": seq = "\r"; break;
          case "Backspace": seq = "\x7f"; break;
          case "Tab": seq = "\t"; break;
          case "Escape": seq = "\x1b"; break;
          case "ArrowUp": seq = "\x1b[A"; break;
          case "ArrowDown": seq = "\x1b[B"; break;
          case "ArrowRight": seq = "\x1b[C"; break;
          case "ArrowLeft": seq = "\x1b[D"; break;
          case "Home": seq = "\x1b[H"; break;
          case "End": seq = "\x1b[F"; break;
          case "Delete": seq = "\x1b[3~"; break;
          case "PageUp": seq = "\x1b[5~"; break;
          case "PageDown": seq = "\x1b[6~"; break;
          case "Insert": seq = "\x1b[2~"; break;
          default:
            if (k.length === 1 && !e.ctrlKey && !e.metaKey) seq = k;
        }
      }

      if (seq !== null) {
        e.preventDefault();
        self.sendText(seq);
      }
      input.value = "";
    });

    input.addEventListener("paste", function (e) {
      var data = (e.clipboardData || window.clipboardData);
      var text = data ? data.getData("text") : "";
      if (text) {
        e.preventDefault();
        self.sendText(text.replace(/\r?\n/g, "\r"));
      }
    });

    var composing = false;
    input.addEventListener("compositionstart", function () { composing = true; });
    input.addEventListener("compositionend", function (e) {
      composing = false;
      if (e.data) self.sendText(e.data);
      input.value = "";
    });
    input.addEventListener("input", function () {
      if (!composing) input.value = "";
    });
  };

  Terminal.prototype.line = function () {
    while (this.lines.length <= this.row) this.lines.push([]);
    return this.lines[this.row];
  };

  Terminal.prototype.newRow = function () {
    this.row++;
    this.line();
    this.trimScrollback();
  };

  Terminal.prototype.trimScrollback = function () {
    if (this.lines.length > this.maxLines) {
      var drop = this.lines.length - this.maxLines;
      this.lines.splice(0, drop);
      this.row = Math.max(0, this.row - drop);
    }
  };

  Terminal.prototype.putChar = function (ch) {
    if (this.wrapPending) {  // 延迟换行：上一字符刚好占满整行
      this.newRow();
      this.col = 0;
      this.wrapPending = false;
    }
    var line = this.line();
    while (line.length < this.col) line.push(" ");
    line[this.col] = ch;
    this.col++;
    if (this.col >= this.cols) {
      this.col = this.cols - 1;
      this.wrapPending = true;
    }
    this.trimScrollback();
  };

  Terminal.prototype.feed = function (text) {
    text = this.pending + text;
    this.pending = "";
    var i = 0, n = text.length;
    while (i < n) {
      var ch = text[i];
      if (ch === "\x1b") {
        var next = this.escape(text, i);
        if (next === -1) {
          this.pending = text.slice(i);
          break;
        }
        i = next;
        continue;
      }
      if (ch === "\r") { this.col = 0; this.wrapPending = false; i++; continue; }
      if (ch === "\n") { this.newRow(); this.wrapPending = false; i++; continue; }
      if (ch === "\b") { this.wrapPending = false; if (this.col > 0) this.col--; i++; continue; }
      if (ch === "\t") {
        var stop = (Math.floor(this.col / 8) + 1) * 8;
        while (this.col < stop && !this.wrapPending) {
          if (this.col < this.cols - 1) this.col++;
          else this.wrapPending = true;
        }
        i++;
        continue;
      }
      var code = ch.charCodeAt(0);
      if (code < 0x20 || code === 0x7f) { i++; continue; }
      if (code >= 0xd800 && code <= 0xdbff && i + 1 < n) {
        this.putChar(ch + text[i + 1]);
        i += 2;
        continue;
      }
      this.putChar(ch);
      i++;
    }
    this.render();
  };

  /* 返回处理完 ESC 序列后的下标；序列不完整返回 -1 */
  Terminal.prototype.escape = function (text, i) {
    var n = text.length;
    if (i + 1 >= n) return -1;
    var c = text[i + 1];

    if (c === "[") {
      var j = i + 2;
      while (j < n) {
        var code = text.charCodeAt(j);
        if (code >= 0x40 && code <= 0x7e) {
          this.csi(text.slice(i + 2, j), String.fromCharCode(code));
          return j + 1;
        }
        if (code === 0x1b) return j;
        j++;
      }
      return -1;
    }

    if (c === "]" || c === "P" || c === "^" || c === "_") {
      var m = i + 2;
      while (m < n) {
        var mc = text.charCodeAt(m);
        if (mc === 0x07) return m + 1;
        if (mc === 0x1b) {
          if (m + 1 >= n) return -1;
          if (text[m + 1] === "\\") return m + 2;
        }
        m++;
      }
      return -1;
    }

    if (c === "(" || c === ")" || c === "*" || c === "+") {
      if (i + 2 >= n) return -1;
      return i + 3;
    }
    return i + 2;
  };

  Terminal.prototype.csi = function (params, final) {
    params = params.replace(/^[?>!<=]+/, "").replace(/:/g, ";");
    var nums = params ? params.split(";").map(function (x) {
      var v = parseInt(x, 10);
      return isNaN(v) ? 0 : v;
    }) : [];
    var n1 = nums.length ? nums[0] : 0;
    var n2 = nums.length > 1 ? nums[1] : 0;
    var line;

    this.wrapPending = false;
    switch (final) {
      case "K":
        line = this.line();
        if (n1 === 0) line.length = Math.min(line.length, this.col);
        else if (n1 === 1) { for (var k = 0; k <= this.col && k < line.length; k++) line[k] = " "; }
        else if (n1 === 2) { line.length = 0; this.col = 0; }
        break;
      case "J":
        if (n1 === 2 || n1 === 3) { this.lines = [[]]; this.row = 0; this.col = 0; }
        else if (n1 === 0) {
          line = this.line();
          line.length = Math.min(line.length, this.col);
          this.lines.length = this.row + 1;
        }
        break;
      case "H":
      case "f":
        this.row = Math.max(0, (n1 || 1) - 1);
        this.col = Math.min(this.cols - 1, Math.max(0, (n2 || 1) - 1));
        this.line();
        break;
      case "A":
        this.row = Math.max(0, this.row - (n1 || 1));
        this.line();
        break;
      case "B":
        this.row = Math.min(this.lines.length - 1, this.row + (n1 || 1));
        this.line();
        break;
      case "C": {
        var right = n1 || 1;
        while (right-- > 0) {
          if (this.col < this.cols - 1) this.col++;
          else this.wrapPending = true;
        }
        break;
      }
      case "D":
        this.col = Math.max(0, this.col - (n1 || 1));
        break;
      case "G":
        this.col = Math.min(this.cols - 1, Math.max(0, (n1 || 1) - 1));
        break;
      default:
        break; /* m 等颜色/模式序列：直接剥离 */
    }
  };

  Terminal.prototype.render = function () {
    if (this.raf) return;
    var self = this;
    this.raf = requestAnimationFrame(function () {
      self.raf = 0;
      var pre = self.pre;
      var nearBottom = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 48;
      var out = [];
      for (var r = 0; r < self.lines.length; r++) {
        out.push(self.lines[r].join("").replace(/[ \t]+$/, ""));
      }
      pre.textContent = out.join("\n");
      if (nearBottom) pre.scrollTop = pre.scrollHeight;
    });
  };

  Terminal.prototype.close = function () {
    this.closed = true;
    try { if (this.ws) this.ws.close(); } catch (_) {}
    try { this.ro.disconnect(); } catch (_) {}
    if (this.measure.parentNode) this.measure.parentNode.removeChild(this.measure);
  };

  /* ---------------------------------- 启动 ---------------------------------- */

  function startClock() {
    function tick() {
      var d = new Date();
      var p = function (n) { return n < 10 ? "0" + n : "" + n; };
      clockEl.textContent = d.getFullYear() + "-" + p(d.getMonth() + 1) + "-" + p(d.getDate()) +
        " " + p(d.getHours()) + ":" + p(d.getMinutes()) + ":" + p(d.getSeconds());
    }
    tick();
    setInterval(tick, 1000);
  }

  function boot() {
    startClock();

    startBtn.addEventListener("click", function (e) {
      e.stopPropagation();
      toggleStartMenu();
    });
    document.addEventListener("click", function (e) {
      if (!startMenu.contains(e.target) && e.target !== startBtn) hideStartMenu();
    });
    desktop.addEventListener("click", function () { selectIcon(null); });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape") hideStartMenu();
    });

    getJSON("/api/apps").then(function (data) {
      state.apps = (data && data.apps) || fallbackApps();
    }).catch(function () {
      state.apps = fallbackApps();
    }).then(function () {
      renderIcons();
      renderStartMenu();
    });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();