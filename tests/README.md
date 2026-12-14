# PowerZoo 测试与覆盖率

在仓库根目录激活独立 Python 环境。若使用 Windows，先按 [Windows 指南](../docs/windows-runtime.md) 配置依赖。

```bash
python -m pip install -e ".[dev,pettingzoo]"
python -m pip check
python -m pytest -q -rs
```

## 选择测试

| 目的 | 命令 |
|---|---|
| 查看跳过原因并关闭覆盖率采集 | `python -m pytest tests -o addopts="" -q -rs` |
| 核对文档、脚本索引和配置示例 | `python -m pytest tests/test_instruction_text.py tests/test_configuration_contract.py` |
| 调频环境与科研接口 | `python -m pytest tests/test_lfc_physics.py tests/test_api_public.py tests/test_api_multifeeder.py` |
| 配对实验、恢复、回放和导出 | `python -m pytest tests/test_api_experiment.py tests/test_api_artifacts.py` |
| 原生仿真和训练入口检查 | `python scripts/check_runtime.py --train` |

可用 `python -m pytest --markers` 查看标记。外部算例、GPU 和服务器专用测试按实际条件运行。缺少数据与跳过项目要单独报告。MATLAB 联合仿真的依赖及运行方法见 [LFC 说明](../envs/lfc/README.md)和 [Research API](../docs/research-api.md)。

## 覆盖率

默认运行会在终端列出未执行的行，并将覆盖率数据写入 `.coverage`。覆盖率只说明测试执行过哪些代码，无法判断物理结果正确或策略有效。

需要按文件浏览覆盖情况时，在同一次测试后执行：

```bash
python -m coverage html -d htmlcov
python -m coverage xml -o coverage.xml
```

浏览器打开 `htmlcov/index.html`，点击文件名即可查看每行状态。XML 供持续集成工具读取。上述文件都可重新生成，无需加入 Git。
