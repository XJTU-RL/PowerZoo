# `envs/grid_common` — 配电网仿真公共底座

本包承载 PowerZoo 所有基于 OpenDSS 的配电网仿真公共设施，独立于具体 RL 奖励函数与任务逻辑，供 `vvc`、`der_vvc`、`dsr`、`district_dispatch`、`cbess`、`distribution_sandbox` 共同复用。

## 核心模块划分

| 模块 | 职责 |
| :--- | :--- |
| `session.py` | `DSSSession`：隔离副本编译、原生上下文（`dss.DSS.NewContext()`）、结构缓存、时间推进与 `apply/solve/finish_interval` 闭环 |
| `devices.py` | OpenDSS 原生元件发现（Load / Capacitor / RegControl / Storage / PVSystem / SVG）与指令校验 |
| `components/` | **独立于场景的可插拔外部物理组件库**（注册表、电气端口、独立外生数据源、纯物理风机模型等） |
| `control_env.py` | `DeviceControlEnv`：同步设备控制流程基类，被 `vvc` 与 `der_vvc` 复用（不含任务奖励） |
| `device_layout.py` | 动作空间布局、全局观测与 CTDE 局部观测字段契约 |
| `scenario.py` / `smartds_source.py` / `smartds_timeseries.py` | 合成时序与 SMART-DS 真实时序数据读取与摘要校验 |
| `measurements.py` / `state.py` / `topology.py` | 节点电压、支路载流、网损平衡与母线拓扑图工具 |
| `adapters.py` / `parallel_adapter.py` / `wrappers/` | 动作数组解析与外部科研插件兼容包装器 |

## 如何新增即插即用物理组件

1. 在 `components/` 下实现纯物理计算内核（不依赖 OpenDSS 与 Gym）并组合电气端口（如 `GeneratorPort`）；
2. 实现 `ExternalComponent` 协议，在 `components/registry.py` 注册逻辑类型名；
3. 在任意场景配置中通过 `components:` 声明挂载母线（或已有 DSS 元件）、物理参数与外生数据源即可接入，无需修改原始 `.dss` 文件和主仿真循环。
