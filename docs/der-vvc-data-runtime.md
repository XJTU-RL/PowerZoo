# DerVVC 数据、设备控制与运行

默认场景在 IEEE34 上协调光伏、储能、调压器和电容。VVC 和 DerVVC 复用 [OpenDSS 会话](../envs/grid_common/session.py)，分别定义奖励。数据配置见 [DataConfig](../envs/grid_common/config.py)，任务参数见 [DerVVCConfig](../envs/der_vvc/base_env/env_config.py)。

## 运行短训练

在已安装依赖的仓库根目录执行。需要额外核验 CUDA 时，给检查命令加 `--require-cuda`。

```bash
python scripts/train.py --config configs/experiments/der_vvc_synthetic_smoke.yaml
python scripts/checks/check_der_vvc.py --train
```

默认短训练使用 CPU HAPPO、19 个智能体、240 步和 10 次更新。检查脚本另测六种 360 步场景、双 worker、集中式 PPO 和验证回放，报告默认写入 `results/validation/der_vvc/`。其他入口见 [IEEE34 SVG](../configs/experiments/der_vvc_svg_smoke.yaml)、[IEEE13 风机](../configs/experiments/der_vvc_13bus_wind_smoke.yaml) 和 [SMART-DS 逐设备时序](smart-ds-import.md)。

## 数据与仿真

公共[时序实现](../envs/grid_common/scenario.py)将合成场景缓存在 `results/grid_common_data/`。以下流程适用于合成与通用 CSV 数据源。SMART-DS 按设备绑定曲线并按天划分数据。

```mermaid
flowchart LR
  A[合成器 或 外部数据转换] --> B[manifest.json + 场景 CSV]
  B --> C[ScenarioDataset：单位/时间/长度/摘要校验]
  C --> D[共享 Env：明确推进数据与动作]
  D --> E[独立 DSS context + 模型工作副本]
  E --> F[实际电压/功率/SOC/奖励]
  F --> G[MARL 适配器]
  F --> H[Gymnasium 集中控制适配器]
```

`ConfigLoader` 负责参数解析；训练父进程先准备数据，缓存按生成参数摘要寻址，
用文件锁避免重复生成。worker只读取同一个不可变数据集。
直接构造 Env 时也经过同一准备函数，不存在另一套默认时序。
文件缺失、负荷映射错误、数据摘要不符或动作非法会报错。训练步遇到物理求解失败时，环境以 `physical_failure` 标记终止并应用惩罚。缺失量测不能当作零值进入统计。

## 单位与基准

| 输入/输出 | 约定 |
| --- | --- |
| 负荷时序 | 无量纲倍率，乘以 DSS 各 Load 的原始 `kW/kvar`，默认保持原始功率因数 |
| 辐照度 | 原生 `kW/m²`，直接赋给 PVSystem.Irradiance；外部 W/m² 必须先除1000 |
| 温度 | 光伏阵列/组件温度，摄氏度，直接赋给 PVSystem.temperature |
| PV 基准 | 原始 DSS `Pmpp`（kW）和 `kVA`；不采用配置中手写的设备数量/容量统计 |
| 储能基准 | 原生 Storage 的 `kWRated/kWhRated/%stored/%reserve/%EffCharge/%EffDischarge` |
| 电压 | DSS 自身电压基准下的 puVmagAngle 幅值，保留实际相导体 |
| 时间 | 秒；data.step_seconds 同时用于数据、DSS StepSize 和储能能量积分 |
| 功率读数 | CktElement.TotalPowers 已经是 kW/kvar，元件吸收为正；Circuit.Losses 是 W/var，转换一次 |
| 主网交换 | `total_power_kw/kvar = -Circuit.TotalPower`，注入配网为正；PV/Storage输出也以发电为正 |

默认 IEEE34 aggressive 方案有 9 台 PV、合计 1,020 kW 的 Pmpp、6 个单相调压器、2 个电容和 2 台储能。每台储能 100 kW / 200 kWh，初始 SOC 50%，保留 10%，充放电效率各 95%，空载有功损耗为零。这些是算例假设，设备铭牌、接线和效率以 DSS 为准。PV864 对应单相变压器和单相 PV，计量保留零电压节点。

## 合成器的明确假设

每个数据集产生 train/validation/test 三个集合，各默认12个独立场景。
随机数由 `SeedSequence([data.seed, split_id, episode_id])` 生成，与策略/worker种子分离。
不同集合不共享文件或随机序列，但仍属于相同生成分布；泛化测试需另设负荷/PV倍率等分布。

- 三条分组负荷模板模拟住宅、商业、工业日变化，共同平滑扰动叠加组内扰动。
  默认通过负荷名称的稳定摘要分组，**这只是基准假设**；可用 `data.load_groups` 明确指定
  DSS负荷名到 residential/commercial/industrial 的映射。不同额定负荷始终保留自己的 DSS 基准。
- 辐照度采用白天正弦包络，加入晴天、持续阴天、连续云遮挡；同一区域PV共用天气，
  没有伪造互相独立的逐分钟天气。生成器按顺序轮转晴天、阴天、云遮挡、晚高峰、高 PV、夜间、负荷不均衡和轻载高 PV 八类场景。每个分片只生成 6 个回合时使用前六类。
- 温度采用日变化环境温度和 `T_target = T_ambient + 31.25 * G`，G单位kW/m²，
  再施加5分钟一阶热惯性。这相当于简化 NOCT=45°C 假设，没有风速模型，不能当作实测组件温度。
- 噪声使用AR(1)连续扰动，系数0.96、幅度由 `data.noise` 控制。
  生成器版本与全部生成参数写入清单；数据集逐文件SHA256固定，训练快照还固定清单SHA256。
- 默认360步×60秒对应6小时。超过6小时的窗口从0点开始，支持最多一整天；
  例如1440步×60秒用于昼夜储能调度。短训练24步只是链路检查。

辐照度、负荷倍率和温度均经过数值范围检查。读入后不再修改/缩放数据；
`load_scale/irradiance_scale/noise/seed/episodes_per_split` 仅用于合成来源。

## 显式生成与文件重放

```powershell
python scripts/cases/generate_der_vvc_data.py --output results/datasets/der_vvc_day --steps 1440 --seed 0
python scripts/train.py --env der_vvc --set env.max_episode_steps=1440 --set env.data.source=files --set env.data.path=results/datasets/der_vvc_day/manifest.json
```

生成器拒绝覆盖非空输出目录。`source=files` 只读取指定清单，非默认的生成器参数会报错，避免误以为可再次缩放文件数据；
场景数量来自清单。适用于已生成数据或外部实测
数据的显式转换结果。气象 TXT 需先核对质量标志、列索引，以及环境温度和组件温度的换算。

CSV固定列：

```csv
time_s,load_residential,load_commercial,load_industrial,irradiance,temperature
32400,0.6,0.8,0.7,0.75,45
32460,0.61,0.79,0.7,0.74,45.1
```

清单必须声明 `schema_version`、`units`（见 `envs/grid_common/scenario.py` 的 `UNITS`）、`origin`、`episodes`。
每项场景声明 `id/split/scenario/file/sha256/steps/step_seconds`。时间轴必须连续，
行数恰好等于场景长度，无表头以外的日期列。实测数据需事先按同一时间窗对齐；
可用绝对秒时间轴，但不得让重叠实测窗口跨训练/测试集合。当前格式提供3组P/Q共同倍率；
逐设备注入使用 [SMART-DS](smart-ds-import.md) 专用接口，不应向通用场景追加未知列。

配置中的 data.path 相对仓库根目录；生成器 --output 相对当前工作目录。
评估 worker 固定读取 validation；最终测试通过单独 `data.split=test` 场景验收进行。
路径、清单摘要和数据生成来源都会进入训练配置记录；重放发现文件变化就报错。

## 动作、时间和奖励

- 每个电容器一个Discrete(2)，每个调压器一个Discrete(action_num)，按 DSS MinTap/MaxTap映射。
- 电池离散动作必须为奇数，中心是0功率，两端为额定充/放电；连续动作[-1,1]。
  先按额定功率、SOC、保留容量与效率限制动作，由原生 Storage 在 `FinishTimeStep()` 更新能量。
  snapshot及可用PV功率探测不推进SOC；每个成功区间只调用一次原生收尾，Python不再重复积分。
- 连续PV动作是 `[有功保留命令, 无功命令]`，两维范围[-1,1]。
  第一维映射为可用光能的0..100%保留比例；第二维映射为剩余kVA圆内的正负无功。
  有功基于同一原生引擎在当前天气下的可用AC功率，无功受该有功下的kVA圆及原生kvarMax/kvarMaxAbs共同限制。
  离散PV动作只控制有功保留比例，无功为0。
- HAPPO高斯动作执行前投影到设备空间；内核仍严格拒绝非法离散动作、NaN和维度错误。
- reset 在首条数据上做初始潮流，不推进储能；step t 使用第t条区间数据，按准静态恒定区间求潮流，再推进原生时钟和Storage能量一次。
  观测包括设备状态、真实电压、天气、三组负荷倍率与回合进度；启用拉格朗日奖励时也包含λ。
- 数据定义完整的有限时域任务，场景结束是 `terminated=True, truncated=False`，
  不借助时间截断mask丢弃末步奖励。若未来添加外部训练时间限制，需另行处理terminal observation。
- 奖励主项为网损、控制成本、按DSS Pmpp归一化的实际PV发电。电压成本独立记录，
  默认公共配置启用 `use_lagrangian_reward`，使 HAPPO 实际收到电压惩罚。
  λ在回合末更新，普通reset保留，显式reset(seed=...)重置λ以便确定性复现。
  此实现是环境端的拉格朗日惩罚，不宣称是带安全保证的CMDP求解器。
- 奖励组件每步只计算一次，日志不会再次更新平滑历史。
  日志的 `pv_utilization` 兼容键现在明确表示实际kW/原始Pmpp，界面显示“PV出力/Pmpp”，
  它不是相对于当天天气可用功率的利用率。网损比例以固定的原生 Load 铭牌kW之和为分母，避免动作改变电压/负荷后同时改变归一化基准。

## 单智能体与多智能体

设备级 MARL 与集中控制分别使用 [VVCEnv](../envs/der_vvc/base_env/marl_adapter.py) 和 [SingleAgentVVCEnv](../envs/der_vvc/single_agent/adapter.py)，底层共用同一 [Env](../envs/der_vvc/base_env/runtime_env.py)。默认设备策略使用共享全局观测。局部观测与组内参数共享见[规模与观测说明](scale-local-obs.md)。

```powershell
python scripts/train_centralized.py --backend sb3_ppo --config configs/experiments/der_vvc_synthetic_smoke.yaml --steps 240
```

集中控制默认使用Box动作，离散设备在适配器内等距量化；全离散环境也可直接使用MultiDiscrete，
不枚举所有设备动作组合。该PPO基线显式映射公共配置中的学习率、网络、gamma、GAE和采样长度，
其余SB3默认值保存在模型中；旁边保存环境YAML及实际SB3运行参数JSON。


## 验收与限制

```bash
python -m pytest tests/test_der_vvc_dataset_runtime.py tests/test_der_vvc_physics.py tests/test_der_vvc_wind_13bus.py tests/envs/der_vvc -o addopts='' -q
```

历史 IEEE34 固定动作验收使用初始机械档位、储能零功率和 PV 可用有功全发。六类场景各 360 步均收敛，夜间末步最低电压仍约 0.849 p.u.。双 worker 在 24 步回合边界自动复位。HAPPO 的 CPU/CUDA 短训、集中式 PPO 更新、模型保存和回放用于核对执行链路，不能证明电压约束始终满足或策略收敛。

原生单位依据：[OpenDSS PV运行条件](https://opendss.epri.com/Operatingconditionsproperties.html)。
组件温度与环境温度的区别参见 [Sandia PV温度说明](https://pvpmc.sandia.gov/modeling-guide/2-dc-module-iv/module-temperature/)。
