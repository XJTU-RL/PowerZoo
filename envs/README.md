# `envs/` 目录架构与场景导航

`envs/` 按**公共底座层**与**独立任务场景层**两层组织，遵循单向依赖约束：
`任务场景层 -> 公共底座层`，禁止公共层反向依赖任务场景，禁止任务场景之间横向导入。

## 一、公共底座层

| 目录 | 职责 | 详细说明 |
| :--- | :--- | :--- |
| `grid_common/` | 配电网 OpenDSS 仿真公共底座（会话、原生设备、可插拔物理组件、场景数据、同步控制基类） | [grid_common/README.md](grid_common/README.md) |
| `render_common/` | 多场景共用的可视化图表、回放录制与导出基础引擎 | [render_common/README.md](render_common/README.md) |
| `env_wrappers.py` | 向量化进程包装器（`ShareSubprocVecEnv` / `ShareDummyVecEnv`） | — |

## 二、任务场景层

| 目录 | 注册名 | 定位与核心特点 | 说明文档 |
| :--- | :--- | :--- | :--- |
| `vvc/` | `vvc` | 经典无功电压控制（调压器、电容器、储能），支持离散与连续 MARL / 集中控制 | [vvc/README.md](vvc/README.md) |
| `der_vvc/` | `der_vvc` | 含分布式能源（PV / 储能 / SVG / 可插拔风机）的约束调压与 CMDP 经济消纳 | [der_vvc/README.md](der_vvc/README.md) |
| `dsr/` | `dsr` | 有源配电网静态故障恢复（真实联络开关拓扑重构与负荷恢复率） | [dsr/README.md](dsr/README.md) |
| `district_dispatch/` | `district_dispatch` | 多区域 DER 协同调度、区域联络线功率计量与经济运行 | [district_dispatch/README.md](district_dispatch/README.md) |
| `cbess/` | `cbess` | IEEE 33 节点多储能集中协调（PISTG-LDCPPO 论文场景） | [cbess/README.md](cbess/README.md) |
| `lfc/` | `lfc` | OpenDSS 配电网 + MATLAB/Simulink 输电网联合负荷频率控制（OHASAC 场景） | [lfc/README.md](lfc/README.md) |
| `distribution_sandbox/` | *(交互沙盘)* | 基于真实 `DSSSession` 的配电交互沙盘与策略回放前端 | [distribution_sandbox/README.md](distribution_sandbox/README.md) |

## 三、架构不变量

由 `tests/test_envs_architecture.py` 自动化守卫：
1. 所有场景均在 `utils/environment_registry.py` 唯一注册；
2. `grid_common` / `render_common` 不得导入任何具体场景包；
3. 各任务场景之间不得互相导入；
4. 新增外部物理设备优先以独立组件形式注册到 `grid_common/components/`，对所有基于 `DSSSession` 的场景即插即用。
