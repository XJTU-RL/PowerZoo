# PowerZoo 脚本索引

从仓库根目录运行下列命令。日常训练、评估、安装和仓库检查保留原路径。专项脚本按用途分组，文件名保持不变。旧笔记中的扁平路径可按文件名在本页检索。跨目录引用优先使用模块调用，例如 `python -m scripts.cases.vvc_case_library list`。

## 常用入口

| 文件 | 用途 |
| --- | --- |
| [scripts/train.py](train.py) | 多智能体训练、插件及配置预检 |
| [scripts/train_centralized.py](train_centralized.py) | 集中式单智能体训练与恢复 |
| [scripts/eval.py](eval.py) | 独立评估、物理账本和沙盘回放导出 |
| [scripts/check_runtime.py](check_runtime.py) | 检查 OpenDSS、spawn、短训和可选 CUDA |
| [scripts/check_repo_conventions.py](check_repo_conventions.py) | 检查分支、工作区、提交和 PR 正文 |
| [scripts/setup_windows.ps1](setup_windows.ps1) | Windows 环境安装 |
| [scripts/export_showcase.py](export_showcase.py) | 生成展示页的原生快照，保留记录的导出器路径和摘要 |

```bash
python scripts/train.py --config configs/experiments/vvc_13bus_smoke.yaml --validate-config
python scripts/eval.py --config configs/experiments/vvc_13bus_smoke.yaml --baseline hold --output results/eval
python scripts/check_runtime.py --train
```

## 环境验收 · checks

- `scripts/checks/check_distribution_packages.py` 在临时目录分别构建平台、协议、物理内核、后端与 Studio，脱离 Studio 短训、导出后重装实测。只检查离线播放器使用 `--viewer-only`，追加 `--chrome` 验证安装版浏览器交互。
- `scripts/checks/check_studio_lab.py` 用 Chrome 验证三馈线权重、研究台复算、分钟步进和历史分支。
- `scripts/checks/check_studio_matrix.py` 在本地权重清单上复算多种子、多工况控制表现和奖励分项。
- `scripts/checks/check_studio_weather_station.py` 核验指定 USCRN 站点的五分钟记录，聚合后在三馈线逐时求解。
- `scripts/checks/check_studio_control.py` 使用指定 HAPPO 和 PPO 权重启动临时服务并用 Chrome 验证控制权与参数同步。


| 文件 | 核验对象 |
| --- | --- |
| `scripts/checks/check_capabilities.py` | 环境与算法兼容性，使用 `--list` 查看声明 |
| `scripts/checks/check_training.py` | 多任务训练及恢复 |
| `scripts/checks/check_vvc.py` | 电压无功控制 |
| `scripts/checks/check_vvc_acceptance.py` | VVC 验收契约 |
| `scripts/checks/check_vvc_case_library.py` | VVC 参考场景与物理读回 |
| `scripts/checks/check_der_vvc.py` | 含分布式能源的 VVC |
| `scripts/checks/check_dsr.py` | 故障恢复 |
| `scripts/checks/check_district.py` | 区域调度 |
| `scripts/checks/check_lfc.py` | 调频环境，`--matlab` 额外检查联合仿真 |
| `scripts/checks/check_studio_svg_e2e.py` | 在临时 13Bus 网络中用 Chrome 核验 SVG 建模、无功、限幅与复位 |
| `scripts/checks/check_distribution_sandbox_browser.py` | 启动沙盘后用 Playwright 和 Chrome 验证浏览器交互 |

## 算例与数据 · cases

| 文件 | 用途 |
| --- | --- |
| `scripts/cases/feeder_catalog.py` | 从校验过的三站接线模型生成 Studio 离线设备目录 |
| `scripts/cases/vvc_case_library.py` | 查询、核验和生成 IEEE34、123 参考场景 |
| `scripts/cases/replay_ieee34_vvc.py` | [生成及比对固定动作轨迹](../docs/case-studies/vvc-ieee34/native-reference.md) |
| `scripts/cases/generate_der_vvc_data.py` | 生成 DerVVC 时序数据 |
| `scripts/cases/download_external_case.py` | 下载指定公开算例或核验本地数据 |
| `scripts/cases/inspect_external_case.py` | 盘点外部算例和文件依赖 |
| `scripts/cases/check_smartds.py` | SMART-DS 物理对照 |
| `scripts/cases/check_uk_mvlv.py` | UK MV-LV 物理对照 |

## 性能与策略基准 · benchmarks

- `scripts/benchmarks/train_distribution_ppo.py` 使用训练集训练 13Bus、34Bus 或 123Bus 集中式 PPO，产出带绑定的分段权重。
- `scripts/benchmarks/benchmark_distribution_control.py` 按合成验证日检查 HAPPO、PPO 与基线，参数见 [复现说明](../studio/OPERATIONS.md)。


- `scripts/benchmarks/benchmark_scale.py` 对比不同网络规模下的分段耗时和峰值内存。
- `scripts/benchmarks/benchmark_vvc.py` 对比 IEEE34、123 合成验证日的控制策略，见[验证协议](../docs/vvc-benchmark.md)。

## 调频工程核验 · lfc

按[工程核验顺序](../docs/lfc-engineering-platform.md)准备输入。例如从根目录执行 `python -m scripts.lfc.verify_lfc_platform_evidence --help` 查看参数。独立研究仓负责三馈线 MARL 实验。

| 环节 | 文件 |
| --- | --- |
| 三馈线固定动作迁移对照 | `scripts/lfc/check_multifeeder_api.py`，`--distribution-only` 仅对照 OpenDSS 实交，其余模式还需 MATLAB 和归档输入 |
| IEEE34 闭环 | `scripts/lfc/check_lfc34_bus8_loop.py` |
| IEEE123 动态能力与传递 | `scripts/lfc/check_lfc_123_availability_dynamic.py`、`scripts/lfc/check_lfc_123_transfer.py` |
| IEEE123 反馈与储能 | `scripts/lfc/check_lfc_123_feedback_engineering.py`、`scripts/lfc/check_lfc123_storage_absorption.py`、`scripts/lfc/score_lfc123_storage_absorption.py` |
| Bus8 响应时序与制图 | `scripts/lfc/check_lfc_bus8_return_order.py`、`scripts/lfc/summarize_lfc_bus8_calibration.py`、`scripts/lfc/plot_lfc_bus8_calibration.py` |
| 平台集成与证据复核 | `scripts/lfc/check_lfc_platform_witness.py`、`scripts/lfc/verify_lfc_platform_evidence.py` |

以下七个模块参与历史实验的导入来源校验、字节摘要校验或研究仓版本绑定，保留在根层。新增调频诊断放进 `scripts/lfc/`。

- 工作点与输入采集：`scripts/check_lfc34_operating_point.py`、`scripts/check_lfc34_coupling_inputs.py`。
- 抽头与柔性负荷：`scripts/check_lfc34_tap_hold.py`、`scripts/check_lfc34_flexible_load.py`。
- 联合仿真与收发：`scripts/check_lfc_123_coupling.py`、`scripts/lfc_bus8_exchange.py`、`scripts/lfc_bus8_receiver.py`。
