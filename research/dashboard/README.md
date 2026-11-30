# UXO 训练看板

本目录保存训练和评价的看板代码。前端位于 [static](static/)，查询及渲染逻辑见 [monitor.py](monitor.py)，本机服务入口为 [server.py](server.py)。看板按声呐原图训练和镜像训练分块展示同 seed 对照。

从 research 目录运行下面的命令。默认入口为 http://127.0.0.1:8770/。训练日志、历史浏览缓存和远程状态来自对应工作站的本地文件与 SSH 配置。仅查看冻结成绩时可直接读 [运行记录](../runs/README.md)。

```powershell
python -B dashboard/server.py --no-remote
```
