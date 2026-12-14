# Windows 安装与运行检查

在 Windows x64 上准备 Git、Conda 和 PowerShell 5.1 或更高版本，在仓库根目录运行命令。[安装脚本](../scripts/setup_windows.ps1)使用 Python 3.10 和 conda-forge，默认创建或复用 `powerzoo-win`。已有同名环境若不适合本项目，用 `-EnvironmentName` 指定新名称。

## 安装

CPU 环境使用下列命令。

```powershell
powershell -File scripts/setup_windows.ps1 -TorchFlavor cpu
conda activate powerzoo-win
```

需要 CUDA 12.4 构建时，先确认本机 GPU 与驱动可用。用独立环境保留 CPU 安装。

```powershell
powershell -File scripts/setup_windows.ps1 -EnvironmentName powerzoo-gpu -TorchFlavor cu124
conda activate powerzoo-gpu
```

脚本设置 `PYTHONUTF8=1`，按所选构建安装 PyTorch，读取 [Windows 依赖清单](../requirements-windows.txt)及其 [Python 3.10 约束](../constraints/windows-py310.txt)，再以可编辑模式安装当前工作树。安装结束前会检查依赖并运行短训练。需要手动管理 Conda 环境时，也可通过 [environment.windows.yml](../environment.windows.yml) 安装依赖，随后执行 `python -m pip install --no-deps -e .` 和下方检查。

## 复核当前环境

```powershell
python -m pip check
python scripts/check_runtime.py --train
python -m pytest tests/test_windows_runtime.py tests/test_config_pipeline.py tests/test_unified_config.py -o addopts="" -q
```

GPU 环境将第二行换为 `python scripts/check_runtime.py --train --require-cuda`。切换工作树时，先核对 `python -c "import sys, envs; print(sys.executable, envs.__file__)"`。导入路径若仍指向旧目录，在目标工作树重新执行可编辑安装。

[运行检查](../scripts/check_runtime.py)在带空格的临时目录使用 IEEE13 副本，验证 DSS-Python 与 OpenDSSDirect 的原生求解、单进程和双进程环境交互，以及 HAPPO 参数更新。成功时输出 `POWERZOO_RUNTIME_OK` 及检查明细。进程须正常退出，遇到异常先确认解释器、Torch 构建与原生库的版本匹配。

[Windows CI](../.github/workflows/windows-runtime.yml)使用 CPU 构建，覆盖的回归测试以工作流清单为准。CUDA、外部算例及 [MATLAB 联合仿真](../envs/lfc/README.md)需要各自的运行条件和验证记录。训练管线通过后，策略效果仍需在独立工况下评估。
