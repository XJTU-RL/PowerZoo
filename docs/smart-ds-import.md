# SMART-DS 逐设备时序与光伏控制

## 数据来源与导入

- 数据集：SMART-DS v1.0（2017 年），NREL 合成配电网，OEDI submission
  [2981](https://data.openei.org/submissions/2981)。项目登记的许可为 CC BY 4.0。使用时请查阅来源页的许可与署名要求。仓库按清单从上游获取，不打包原始数据。
- 引用：B. Palmintier et al., "SMART-DS Synthetic Electrical Network Data
  OpenDSS Models for SFO, GSO, and AUS," OEDI, 2020；方法论文 EPSR 190,
  106665 (2021), doi:10.1016/j.epsr.2020.106665。
- 接入算例（文件清单型登记，逐文件 SHA-256 钉扎，清单 JSON 提交仓库）：
  - `smart_ds_sfo_p4udt4`：SFO/P4U 的 **p4udt4** 馈线（4kV 城市馈线），含
    base_timeseries（无 PV 对照）与 solar_high_batteries_none（6 台 PV）两个
    入口；71 文件 / 39.5MB（`configs/external/smart_ds_sfo_p4udt4_files.json`）。
  - `smart_ds_gso_rdt1534`：GSO rural 的 rhs0_1247 变电站 **rdt1534** 馈线
    （12.47kV 农村馈线，472 台 PV）；452 文件
    （`configs/external/smart_ds_gso_rdt1534_files.json`）。
- 下载/发现/校验：`scripts/cases/download_external_case.py --case <id> [--discover]`。
  `--discover` 联网从 S3 列举+解析 LoadShape 引用自动生成最小清单（不含未被
  引用的曲线与兄弟馈线）；日常下载只依赖已提交清单，逐文件校验 SHA-256，
  篡改即报错。**不下载完整区域。**

### 派生修改（逐条登记于 manifest，原始 SHA-256 同步记录）

当前 DSS C-API 0.14.5 与 2017 年模型的参数差异，以精确文本替换修补并记录：

| 文件 | 替换 | 理由 |
| --- | --- | --- |
| PVSystems.dss（两算例） | `kvarlimit=` → `kvarMax=` | 旧参数在当前引擎已拆分为 kvarMax/kvarMaxAbs；映射到发出侧上限，吸收侧随引擎默认（=kvarMax） |
| PVSystems.dss（两算例） | `VV_RefReactivePower` → `RefReactivePower` | InvControl 参数 2020 年官方改名（引擎报错提示） |
| Master.dss（两个算例的已登记入口） | 注释编译期的全年 `Solve` | 避免每次 reset 重放 35,040 步并遗留控制器状态，仿真时由接口按区间推进 |

[文件登记](../utils/external_cases.py)对 SFO 的两个入口分别应用第三类变更。已下载旧副本时，应先核对本地清单和补丁版本。

```bash
python scripts/cases/download_external_case.py --case smart_ds_sfo_p4udt4
python scripts/cases/download_external_case.py --case smart_ds_sfo_p4udt4 --verify --deep
python scripts/cases/check_smartds.py
python -m pytest tests/test_smartds_import.py tests/test_real_timeseries.py -o addopts="" -q
```

运行另一条馈线时使用 `smart_ds_gso_rdt1534`。缺少外部数据时，相关实测回归会跳过。

## 原生清单

引擎实测（solar_high_batteries_none 变体，`scripts/cases/inspect_external_case.py`
同款清单机制）：

| 项 | p4udt4 | rdt1534 |
| --- | --- | --- |
| 母线/电气节点 | 71 / 156 | 2150 / 4173 |
| 负荷对象 | 36（14 对中心抽头单相 + 4 三相 + 独立单相） | 1440 |
| PVSystem | 6（两相 240V；pf∈{1,±0.95}；kVA<Pmpp 的容量受限台；kvarMax=1.1 非对称台） | 472（218 台 kvarlimit、217 台绑定 InvControl） |
| 原生 InvControl | 1（VOLTVAR，6 点 IEEE1547 风格曲线） | 217 |
| 调压器/电容/储能 | 0 / 0 / 0（batteries_none 变体） | 0 / 0 / 0 |

## 逐设备时序与训练

[时序接口](../envs/grid_common/smartds_timeseries.py)按当地标准时的原始行号对齐 35,040 点。SFO 为 UTC−8，GSO 为 UTC−5。步长 900 秒，一天 96 步，无夏令时插值。负荷按 DSS 铭牌乘以逐设备曲线。中心抽头用户有两个共享曲线的 Load，每个对象的铭牌已折半，逐个写入即可。PV 输入为 kW/m² 和环境温度 °C。引擎用 snapshot 模式，负荷乘子必须等于 1，避免重复应用曲线。

[训练与仿真](../envs/grid_common/smartds_source.py)共用主文件、外部清单和日划分。`env.smartds_series` 明确选择原始逐设备时序，不再用合成场景。按日划分 train 和 validation，核对当前分片、清单摘要及实际编译副本。两种数据都来自合成电网，不能当作现场测量。

```bash
python scripts/train.py --config configs/experiments/der_vvc_p4udt4_smartds_shorttrain.yaml \
  --set algo.share_param=group --set train.n_rollout_threads=2 \
  --set train.num_env_steps=480 --set train.episode_length=60 \
  --set model.use_recurrent_policy=false --set device.cuda=false
```

以上配置使用第 0、1 天训练，第 2 天验证；rdt1534 使用 [独立预设](../configs/experiments/der_vvc_rdt1534_smartds_shorttrain.yaml)。如需在同一馈线上使用 PowerZoo 合成场景，见[局部观测示例](scale-local-obs.md)。

## 光伏控制

- `env.pv_control_mode` 取 `legacy` 时遵循 `pv_control_enabled`。取 `fixed` 时不接管 PV。取 `rl` 时仅接管 `pv_control_devices` 中指定的设备，缺省为全部。每次编译后检查原生 InvControl 绑定并记录控制权，避免重复写入。
- `pv_action_mode=pq` 控制有功保留比例和无功。`q_only` 保留可用有功，仅给无功指令。实际输出受容量圆和正负无功上限约束。探测不推进能量或时间。
- DerVVC 接入 SMART-DS 时使用 `pv_plan: none`，避免错误叠加 34Bus_PV 的光伏方案。

## p4udt4 历史基线

以下数据来自 2017-01-01 的 96 个 15 分钟区间。原生模式和静态功率因数模式用于对照，另两种模式使用固定示例动作。其数值来自历史引擎和当时的补丁版本，不代表更新补丁后的复跑结果或学习算法表现。

| 指标 | native（原生控制） | fixed（静态 pf） | rl_q_only | rl_pq |
| --- | --- | --- | --- | --- |
| 求解失败 | 0/96 | 0/96 | 0/96 | 0/96 |
| 网损 kWh | 162.4 | 162.4 | 229.8 | 172.9 |
| PV 实际发电 kWh | 1480.6 | 1480.6 | 1488.0 | 1112.1 |
| PV 可用 kWh（探测口径） | —（不探测） | —（不探测） | 1482.8 | 1482.8 |
| 限发 kWh | — | — | 0 | 370.7 |
| 电压 min–max pu | 1.017–1.091 | 1.017–1.091 | 1.017–1.113 | 0.999–1.061 |
| 越限步数（>1.05 或 <0.95） | 28/96 | 28/96 | 96/96 | 15/96 |
| 最大越限 pu | 0.041 | 0.041 | 0.063 | 0.011 |
| 最大支路负载率 | 3.53 | 3.53 | 3.33 | 2.64 |
| 单步均耗时 | 4ms | 4ms | 4ms | 4ms |

在原始对照中，原生 Volt-Var 与固定模式的读数一致。DSS C-API 0.14.5 下观察到带 `RefReactivePower` 的 InvControl 响应受限，不能据此断言两种控制等效。馈线存在高电压与重载，正无功命令会进一步抬高电压。零无功探测与实际带无功运行的电压不同，实测发电量可能略高于探测值。逐步报告由 `scripts/cases/check_smartds.py` 生成。
