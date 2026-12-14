# 训练入口与参数流整理

## 当前入口

[环境注册表](../utils/environment_registry.py)包含六个环境家族。按任务和算法选择入口。

- 同步多智能体训练通过 `scripts/train.py` 调用 `utils/train_cli.py`，支持 `vvc`、`der_vvc`、
  `dsr`、`district_dispatch` 和 `lfc`。兼容路径 `examples/multi_agent/scripts/train.py` 复用同一函数。
- 集中控制通过 `scripts/train_centralized.py` 选择后端。支持 VVC、DerVVC、DSR、District 和 CBESS。
  后端与环境的组合由 `utils/single_agent/backends.py` 校验。LDCPPO 仅用于 CBESS，复跑前请按
  [集中控制说明](../utils/single_agent/README.md)准备数据。
- LFC 使用 `configs/experiments/lfc_13bus_ohasac_quickstart.yaml` 和 `configs/training/lfc_smoke.yaml`。
  MATLAB 联合仿真依赖与 OHASAC 的运行边界见 [LFC 说明](../envs/lfc/README.md)。

旧 Stackelberg 定价环境与 `sequential_ppo` 已退役。其历史验收记录不代表现行入口支持这些配置。

下图展示同步训练的配置流转。

```mermaid
flowchart TD
    A[算法默认参数 + 环境dataclass字段] --> C[ConfigLoader：合并、校验、来源]
    B[系统引用 + 训练预设 + 环境/实验差异 + CLI] --> C
    C --> D[唯一可序列化配置：algo_args / env_args]
    D --> E[prepare_run：确定实际种子、数据清单与摘要]
    E --> F[Runner：快照、模型、训练/评估调度]
    F --> G[环境注册表 + spawn worker]
    G --> H[每个worker构造一次环境dataclass]
    H --> I[各环境专用包装器与物理核心]
```

配置职责：

| 位置 | 唯一职责 |
| --- | --- |
| `configs/algos_cfgs/` | 算法默认值及其字段/类型依据 |
| `configs/systems/` | 系统路径、设备说明、拓扑及系统级配置 |
| `configs/envs_cfgs/` | 聚焦某环境的参数、推荐训练节与系统选择 |
| `configs/training/smoke.yaml` | VVC、DerVVC、District 和 DSR 的公共短训练参数 |
| `configs/experiments/` | 某次实验的选择与差异 |
| 环境dataclass | 该环境允许的字段、类型及约束 |
| DSS模型 | 实际电气设备、额定值、接线与原生物理参数 |

DSR 和 District 的推荐训练参数保存在环境文件。通用短训练实验通过 `training_ref: smoke`
引用同一套 CPU HAPPO 训练设置。每个实验可以覆盖环境时长和算法采样步数。

## 删除了哪些冗余流转

| 原路径/做法 | 当前处理 |
| --- | --- |
| SmartGrid父进程为准备数据重复构造完整SmartGridConfig | 共享prepare_run只读取已校验的data子配置 |
| MARL与SB3分别绑定数据路径/摘要和来源 | 共用prepare_run，同一清单绑定与幂等来源记录 |
| 随机种子到Runner时才再次选择 | 入口选择一次并冻结，数据种子独立，实际值进入来源记录 |
| District：字典→dataclass→asdict→再规范化和构造dataclass | 工厂直接把typed对象交给包装器和核心 |
| DerVVC：dataclass→大份旧info字典→奖励旧别名映射 | 正式奖励直接读取 DerVVCConfig |
| 环境配置类清单与工厂if/elif各维护一份环境列表 | 一个EnvironmentSpec注册表同时声明配置类、包装器和进程策略 |
| VVC复制公共log_train/log_env实现 | 删除重复实现，继承公共日志行为 |
| 单指标add_scalars反复生成目录，Windows评估阶段路径超长 | 公共ScalarWriter把标签写入同一个事件文件，同时保留summary.json |
| 并行返回格式错误后构造全零数据继续训练 | 报错停止；检查智能体数量和数值有限性 |

保留两种必要边界，不为了减少行数强行合并：

1. 最终字典负责进程传输、快照和来源；worker内的dataclass负责消费方类型契约。
   解析时和worker构造时的校验作用不同，不再缓存一个可能与字典不同步的第二份配置对象。
2. 同步 MARL 的环境包装器负责智能体空间、动作和观测，集中控制入口负责对接相应后端。
   两种训练方式共用物理内核，但回合边界与输入输出约定分开核验。

## 六个环境家族

注册的包装器接收 `(config, rank=None)`。同步 MARL 的 reset 返回 3 项，step 返回 6 项。
即使只有一个 worker，训练与评估也使用隔离的子进程。CBESS 使用集中控制接口。

| 家族 | 配置类 | 执行边界 |
| --- | --- | --- |
| VVC | VVCConfig | 经典电压无功控制，直接消费类型化配置 |
| DerVVC | DerVVCConfig | 光伏、储能等设备协同控制，复用公共场景与物理内核 |
| DSR | DSRConfig | 故障场景与恢复动作约束 |
| District | DistrictDispatchConfig | 设备与分区拓扑按配置映射到网络 |
| LFC | LFCConfig | OpenDSS 与 MATLAB/Simulink 联合仿真 |
| CBESS | CBESSConfig | 集中控制，约束成本通过 `info["costs"]` 传递 |

## 旧脚本清点与归档

活动Python、Shell、导入与配置引用已清点。共归档30个文件，统一追加`.txt`，
保留原相对目录。逐文件原因、替代入口及LF规范化SHA256见
[归档清单](../archive/legacy-training/manifest.json)。

- 3个旧单智能体训练脚本，以及仅服务这些入口的2套配置类、Logger、2个工具模块、8个算法YAML。
- 旧 VVC 单智能体环境 YAML 已归档。
- DAN旧独立训练器和argparse配置；其命名空间/字典混用不符合公共runner契约。
- 3个仅设置环境默认名的Python启动器；改用公共入口和实验YAML。
- 7个维护独立参数默认值或调用失效CLI的Shell启动器。
- 对退役SingleAgentConfig/Logger/动作方法的旧测试；活动测试改为共享内核真实契约验证。

仍在注册使用的算法/网络/研究runner没有因为旧启动器失效被删除。
数据预处理、渲染、部署、监控和绘图脚本有独立用途，未当作“没有训练引用”而删除。
兼容加载器和通用CLI路径有现存调用，也保留为薄层。

## 启动与扩展

```powershell
conda activate powerzoo-win
python scripts/train.py --config configs/experiments/der_vvc_synthetic_smoke.yaml
python scripts/train.py --config configs/experiments/dsr_13bus_smoke.yaml --print-config
python scripts/train.py --config configs/experiments/district_dispatch_smoke.yaml --explain env.market.base_price_yuan_kwh
python scripts/checks/check_training.py
```

同一环境增加实验：新增一份实验YAML，选择训练预设并写环境差异。
例如公共采样设置从smoke继承，`env.max_episode_steps`依然由环境实验单独定义，
不与`train.episode_length`混淆。

增加环境字段：在该环境dataclass声明并由组件直接消费，不新增另一套字段表。
增加环境家族：登记EnvironmentSpec、提供同契约包装器、环境预设和logger；
需要系统拓扑投影时扩展公共解析器的系统投影方法。无需新增训练脚本。
VVC、DerVVC、District 和 DSR 的共享数据准备见 `utils/training_setup.py`。外部算法可使用 `--plugin` 加载。

## 历史验收及边界

以下结果来自 `codex/training-entrypoints`（基于 `3f47f9f4`）和 `codex/config-simplicity`
（基于 `1c0f050e`）阶段。文中的五环境、旧 UI 和当时的测试路径按原有版本理解。
后续物理重构见[实施记录](physics-refactor-progress.md)。

2026-10-28，配置精简后重新验收，本机Windows/Python3.10/Torch2.6.0+cu124/RTX3080：

- 五类环境通过 `scripts/checks/check_training.py` 从公共CLI分别执行CPU HAPPO训练240步、10次更新，
  在第5和第10次更新各评估2个回合，完成模型保存，140个本轮模型文件的张量均为有限值。共享smoke显式每10次更新保存，
  不继承长训练的保存周期；模型文件数因此与前期记录不同。
- 另用不同的电价/24小时倍率、SOC边界、关闭邻居观测完成District 240步/10次更新及评估，
  12个模型文件参数有限。行为测试分别核对这些参数的实际效果。
- 模型验收在临时副本上执行，结束后清理副本；检查脚本会汇总失败并返回非零。
- 通用Windows运行检查通过原生DSS双接口、VVC单/双worker、CPU/CUDA短训练。
- SmartGrid专项检查完成六类360步场景、双worker自动reset、CPU/CUDA各240步训练、
  12个validation回合、SB3 PPO96步；本轮88个MARL模型文件参数均为有限值。
- 回归测试覆盖参数来源、重放、UI与CLI、归档内容、字典/typed边界、种子冻结、
  日志长标签、错误返回停止，以及原生数据/动作/能量和单/多智能体一致性：202 passed，0 skipped。
- `pip check`、活动Python编译与Git差异检查通过。归档30个文件的内容摘要已与基点提交逐项核对。

测试命令：

```powershell
python -m pytest tests/test_configuration_effects.py tests/envs/vvc/test_env_register.py tests/test_training_entrypoints.py tests/test_configuration_contract.py tests/test_config_pipeline.py tests/test_unified_config.py tests/test_der_vvc_dataset_runtime.py tests/test_windows_runtime.py tests/envs/der_vvc/test_env_config.py tests/envs/der_vvc/test_single_agent.py -o addopts='' -q
```

本轮DSR恢复任务记录了5次潮流未收敛告警，报告明确保留该数量。
通过训练链路不代表故障恢复过程的所有状态均收敛，也不代表其研究物理模型已全面审核。
SmartGrid仍有低电压场景；各环境短训练均不用于宣称策略收敛或约束满足。
其他电路、算法组合及浏览器界面需要分别验证，本次UI只验证注册、配置生成和启动路径。

完整输出在 `results/validation/entrypoints/`，五环境结果为`report.json`及各环境日志；
模型在`results/entrypoints/runs/`。本次配置精简的pytest、Windows运行、SmartGrid运行及
District差异训练日志另外汇总于`results/validation/config_simplicity/`。生成结果不提交Git。
验收快照记录的`dss_folder`是已清理的临时副本；若要继续使用验收权重，需显式把该路径
覆盖为相应正式模型目录。正常启动训练时的配置快照则记录用户指定的模型路径。

## 多任务统一预检与独立回放契约（v1.1 对齐）

以下四类任务可用 `scripts/eval.py` 导出物理账本。训练入口的 `--validate-config` 检查配置，
额外的能力预检仅对已声明的 VVC 多智能体训练组合启用。

- **配置预检**：`python scripts/train.py --config <experiment.yaml> --validate-config`
- **固定权重/基线独立回放与物理账本导出**：`python scripts/eval.py --config <experiment.yaml> --baseline hold --compare-baseline all_high --episodes 1 --output <dir>`（或 `--checkpoint <path>`）

| 任务家族 | 交互模式 | 动作掩码遵守 | `scripts/train.py --validate-config` | `scripts/eval.py` 物理账本 | 边界说明 |
| --- | --- | --- | --- | --- | --- |
| `vvc` | 同步 MARL / 集中式 | 无 | 已验 | 已验（基线 + On/Off-Policy/QMIX/SB3） | 支持 `phase_to_neutral` / `line_to_line` 电压口径 |
| `der_vvc` | 同步 MARL / 集中式 | 无 | 已验 | 已验（基线 + 物理指标） | 含 PV/储能/SVG 与可选 Lagrangian 奖励 |
| `dsr` | 同步 MARL（带故障掩码） | 已验（严格过滤 `available_actions`） | 已验 | 已验（含失电节点真实 0 p.u. 计量） | 故障恢复失电节点不伪造非零电压 |
| `district_dispatch` | 同步 MARL | 无 | 已验 | 已验（分区潮流/损耗/奖励） | 需保持与拓扑一致的分区映射 |

历史版本还验收过 Stackelberg 的顺序独立 PPO 冻结权重回放，使用逐主体收益。当前账本入口已移除该任务。
