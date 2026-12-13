# PowerZoo Studio

先读 [规格](SPEC.md) 和 [交接表](PROGRESS.md)。源码根目录下运行 `python -m studio --port 8767`，浏览器打开 http://127.0.0.1:8767/ 。手动模式需要 PowerZoo 的运行环境。`python -m envs.distribution_sandbox` 仍可用。

## 单独开发和分发

```powershell
python -m studio --offline --port 8768
python -m pip wheel ./studio --no-deps --wheel-dir results/studio-wheel
```

将生成的 wheel 安装到另一套空环境，在仓库外执行 `python -m studio`。只读播放器内含网页和示例文件，仅需 Python 3.10+ 标准库。也可加 `--replay <可信的本地录制文件>`。请将独立包与 PowerZoo 源码安装在不同的环境中，两者均提供 studio 包。在线适配器只随 PowerZoo 源码提供。静态模块直接以 ES modules 运行，无 CDN 或 Node 构建依赖，新增资源需在 backend.ASSETS 登记。默认仅监听回环地址。

## 兼容与验证

录制继续使用 `scripts/eval.py --sandbox`，具体命令见[原始设计第七节](../docs/plans/2026-12-13-distribution-sandbox.md)。更新分发前在干净目录安装 wheel 并验证播放。开发时重新加载页面即可更新网页模块，修改 Python 后需重启服务。
