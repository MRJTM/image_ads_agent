# 网页桌面（desktop）

一条命令启动（端口 9005，监听 `::`）：

```bash
bash run.sh
# 或：HOME=/home/tiger /usr/bin/python3 app.py --host :: --port 9005
```

公网访问：`mlx export --port 9005 --public`，把输出 URL 发给用户打开。

桌面图标（双击打开窗口）：

- 🌐 浏览器：内嵌 `:9004`（`webs/remote-browser`），画面是这台机器上真实的 Chromium，可点、可输入、可登录。
- 📊 可视化：内嵌 `:9003/rollout_viz/run_20261121T215526/`（rollout 可视化）。
- ⌨️ 终端：WebSocket `/ws/term` + `pty.fork()` 起的 `bash -l -i`，支持 Ctrl+C、方向键、粘贴、窗口缩放。
- 📈 系统：轮询 `/api/sys`，显示 GPU 利用率/显存、磁盘、负载、运行时长。

窗口可拖动、最大化、最小化、关闭；底部任务栏含开始菜单、窗口按钮与实时时钟。
注意：终端是真 shell，不要把这个端口暴露给不信任的人。