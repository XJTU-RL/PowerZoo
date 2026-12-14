# Changelog

本文件记录 PowerZoo 平台主线的阶段性发布变更。各独立科研案例的实验与论文结论在其各自科研仓库维护，不计入平台发布说明。

## [Unreleased]

### Added
- 新增[三馈线 Research API](docs/research-api.md)、[IEEE 34/123 合成验证基准](docs/vvc-benchmark.md)、独立电压规则和原生控制对照，以及受信任插件的冻结回放入口。

### Changed
- 配电网任务复用同帧电气状态。统一设备与观测映射、分绕组负载率、拓扑和 SMART-DS 输入绑定。精简帧保留未采集标志，越限母线比例使用有量测的母线作分母。
- 物理回放账本升级到 schema 2，增加实际场景、有效分母、失败、逐日配对和任务指标。旧报表按版本分开读取。

### Fixed
- 修正线间电压被相电压覆盖、顺序定价读错时刻、集中回放场景索引和模型绑定校验。规模测试遇到错误不再报告零延时或成功退出。

### Removed
- 清理旧训练界面、退役任务的操作说明、历史实施清单及旧站资源。当前命令见[脚本索引](scripts/README.md)，文档按任务从[导航](docs/README.md)进入。
- 继续 #83 的清理，移除退役 QMIX 实现 `algorithms.actors.m_Qmix`、`models.policy_models.{m_qmix_policy,qmix_mlp_policy}` 及其专用的 `utils.{mlp_buffer,popart,segment_tree}`。直接导入这些旧模块的外部实验请固定旧提交，或迁移到 [QMIX/VDN 公共入口](docs/discrete-marl-vvc.md)。现役 Q 网络、混合器和配置保留。
- 清除没有对应 Git 索引项的五条历史子模块声明。原生 DSS 仍由 Python 依赖提供。

## [1.1.0] - Research-Ready Platform & Cross-Platform Parity

### Added
- **独立进程统一回放与物理账本 CLI（`scripts/eval.py`、`utils/eval_replay.py`）**：支持 On-Policy / Off-Policy / Value-Decomposition（QMIX/VDN）/ 集中式 SB3 / 顺序独立 PPO（Stackelberg）全族冻结权重独立重放与基线配对对照（`hold`/`all_low`/`all_high`），严格验证参数摘要不变并导出结构化 JSON/CSV 物理账本。
- **通用 PettingZoo Parallel 适配器与科研可组合 Wrapper 原语**：泛化 `envs/powergrid/parallel_adapter.py`（`PowerGridParallelAdapter`），并新增 `envs/powergrid/wrappers/`（`TelemetryDelayWrapper`、`LocalGraphObservationWrapper`、`ActionMaskWrapper`、`CustomRewardWrapper`）。
- **外部算法/策略插件钩子**：新增 `utils/plugin_registry.py` 与 `scripts/train.py --plugin <module:factory>`，支持独立科研仓无需分叉主线即可接入自定义 Runner/策略。
- **纯 OpenDSS 多馈线独立会话与精确快照/反事实分岔原语**：新增 `envs/powergrid/multi_session.py`（`MultiFeederSessionManager`、`capture_snapshot`/`restore_snapshot`、`branch_counterfactual`），实现多异构馈线隔离与 `atol=1e-7` 精确状态复原。
- **线间电压口径与算例库能力分层**：`VVCConfig` 与 `DSSSession.read_state` 新增 `voltage_basis: phase_to_neutral | line_to_line`（按复数相量差 `|V_a - V_b|/(sqrt(3)*kVBase)` 计量 AB/BC/CA，服务 IEEE 37 等 Delta 馈线）；补齐 IEEE 123 L2/L3 回归、热限溯源声明与 `scenarios/vvc/cases.yaml` L1–L4 诚实边界。
- **五大任务族契约对齐与跨平台分层 CI**：对齐 `vvc`/`smartgrid`/`dsr`/`district_dispatch`/`stackelberg` 的 `--validate-config`、掩码遵守与物理账本；升级 Windows/Linux 分层 PR 门禁并新增 Nightly PettingZoo 与规模基准矩阵（`.github/workflows/nightly-full-matrix.yml`）。
- **独立科研仓脚手架模板与平台参考轨迹**：新增 `templates/research-study-template/` 与 `docs/case-studies/vvc-ieee34/` 24 步黄金参考及跨平台复验脚本。

### Changed
- **规模化热路径零偏差优化（`envs/powergrid/session.py`、`envs/powergrid/control_env.py`）**：在结构缓存中预缓存支路与注入元件有序清单，统一全网相电压单次批量读取（消除数千次 `SetActiveBus` 往返），去除 `element_info` 重复 `SetActiveElement`，使用 OpenDSS 原生 `Loads` 游标并在完整模式下复用已读负荷功率，保证与原有观测/物理量逐位等价。
- **清理与边界收敛**：移除零引用历史 `runners/Qmix_runner.py` / `Qmix_base_runner.py`，建立 `scripts/README.md` 四层索引；`setup.py` 收敛打包边界并新增 `pettingzoo` extra。

### Fixed
- Windows 原生跨平台基线修复：`.gitattributes` 对 `node_systems/**` 与 `scenarios/**` 启用 `-text`；`envs/powergrid/scenario.py` 统一 LF 换行输出 `manifest.json`；`scripts/benchmark_scale.py` 与 `scripts/check_uk_mvlv.py` 补齐 Win32 峰值内存采集。

## [1.0.0] - Platform Baseline

### Core Platform Capabilities
- **物理底座与算例库**：原生 OpenDSS 会话封装（`envs/powergrid/`），支持 IEEE 13 / 34 / 37 / 69 / 123、34Bus_PV、33Bus_CBESS、8500/9500-Node 与 DSR 故障恢复算例，提供 `scenarios/vvc/cases.yaml` 与 `scripts/vvc_case_library.py` 算例摘要登记。
- **公共训练与集中控制入口**：`scripts/train.py`（覆盖六类电力环境与能力预检）、`scripts/train_centralized.py`（SB3 PPO/SAC/TD3、LDCPPO、CBESS）。
- **算法与接口适配**：支持 HAPPO、MAPPO、IPPO、COMA、QMIX/VDN（`ValueDecompositionRunner`）、MADDPG/MATD3 连续储能离策略回放，以及 VVC PettingZoo Parallel 适配器（`envs/vvc/parallel_adapter.py`）。
- **跨平台运行时验收**：支持 Windows 原生与 Linux 下的 `scripts/check_runtime.py --train`（CUDA 可选 `--require-cuda`）。

### Known Boundaries
- 平台基线仅声明配置校验（L1）、固定动作物理闭环（L2）与短训/重载通路（L3）；正式长训练与独立留出科研评估（L4）由各独立科研仓库按协议单独验证。
- 可选外部算例（SMART-DS、UK MV-LV、Ausgrid）、`pettingzoo` 协议测试与 MATLAB/Simulink LFC 联合仿真按环境能力分层运行。
