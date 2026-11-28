# remote-browser（可接管的远程浏览器）

一条命令启动：`bash run.sh`（默认端口 9020，CDP 9222）。监听地址是 `::`（IPv6 通配），因为 `mlx export --public` 只把流量转到 pod 的 IPv6 地址；Linux 下 `::` 同时接受 IPv4，所以本机 `127.0.0.1:9020` 也能用。

拿公网 URL（由上层统一执行，本目录不跑）：

```
mlx export --port 9020 --public
# 输出形如 https://xxxxxxxx.merlin-devbox.tiktok-row.org
```

把该 URL 发给用户，用浏览器打开即可：

- 画面上是这台机器上真实 Chromium 的实时画面（JPEG，画质可调）。
- 鼠标点/拖/滚轮、键盘输入直接接管；地址栏回车导航；`←` `→` `⟳` 后退/前进/刷新；`＋` 开新标签，标签上的 `×` 关闭。
- 登录/2FA：在底部粘贴框贴验证码或账号密码，点“输入”即键入远程页面当前焦点（Ctrl+Enter 同效）。
- 需要 Agent 操作时，点右下角「控制方」徽标切换显示；双方不要同时抢鼠标。
- 单用户、无鉴权，链接只应发给用户本人；服务不记录 cookie/token。
- 自签/内网 CA 证书默认忽略（`--ignore-certificate-errors`）。