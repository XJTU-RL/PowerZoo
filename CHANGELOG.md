# Changelog

本文件记录 PowerZoo 平台主线的阶段性发布变更。各独立科研案例的实验与论文结论在其各自科研仓库维护，不计入平台发布说明。

## [Unreleased]

### Added
- 明确平台开发与科研解耦架构：`docs/platform-development-guide.md` 与架构守卫测试 `tests/test_platform_decoupling.py`（禁止平台核心包反向导入 `research/`、禁止公共实验配置含本机绝对路径）。
- 打包边界收敛：`setup.py` 通过 `find_packages(exclude=...)` 排除 `tests`、`templates`、`research`、`archive` 等非平台运行时目录，并在 `extras_require` 新增 `pettingzoo` 可选依赖组。

### Fixed
- Windows 原生跨平台基线修复：`.gitattributes` 对 `node_systems/**` 与 `scenarios/**` 启用 `-text` 保留跨平台精确字节与 SHA-256；`scripts/benchmark_scale.py` 与 `scripts/check_uk_mvlv.py` 改为跨平台条件导入 `resource` 并补充 Win32 峰值内存采集。

## [1.0.0] - Platform Baseline

### Core Platform Capabilities
- **物理底座与算例库**：原生 OpenDSS 会话封装（`envs/powergrid/`），支持 IEEE 13 / 34 / 37 / 69 / 123、34Bus_PV、33Bus_CBESS、8500/9500-Node 与 DSR 故障恢复算例，提供 `scenarios/vvc/cases.yaml` 与 `scripts/vvc_case_library.py` 算例摘要登记。
- **公共训练与集中控制入口**：`scripts/train.py`（覆盖六类电力环境与能力预检）、`scripts/train_centralized.py`（SB3 PPO/SAC/TD3、LDCPPO、CBESS）。
- **算法与接口适配**：支持 HAPPO、MAPPO、IPPO、COMA、QMIX/VDN（`ValueDecompositionRunner`）、MADDPG/MATD3 连续储能离策略回放，以及 VVC PettingZoo Parallel 适配器（`envs/vvc/parallel_adapter.py`）。
- **跨平台运行时验收**：支持 Windows 原生与 Linux 下的 `scripts/check_runtime.py --train`（CUDA 可选 `--require-cuda`）。

### Known Boundaries
- 平台基线仅声明配置校验（L1）、固定动作物理闭环（L2）与短训/重载通路（L3）；正式长训练与独立留出科研评估（L4）由各独立科研仓库按协议单独验证。
- 可选外部算例（SMART-DS、UK MV-LV、Ausgrid）、`pettingzoo` 协议测试与 MATLAB/Simulink LFC 联合仿真按环境能力分层运行。
