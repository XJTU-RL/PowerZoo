# VVC 经典基准与物理量测

新参考场景的来源、配置和南洋单点验收见 [VVC 算例库](vvc-case-library.md)。

VVC 控制原生电容、调压器和储能。主动光伏控制见 [DerVVC](der-vvc-data-runtime.md)。两者共用 `envs/grid_common/` 的场景、设备执行、动作适配、状态和回放。

## 物理模型与时间

- IEEE13、34、123使用各自目录中的静态 `network.dss`。不在worker中生成DSS或LoadShape文件。
- `network.dss`保留原馈线接线、Load模型/额定值、变压器、RegControl、电容及电压基准；
  不执行旧daily模式或从历史CSV重复施加负荷。123的负荷定义单独保存在 `IEEE123Loads_static.dss`。
- 旧Generator电池迁移为原生Storage。因为旧模型没有可核验能量额定值，明确采用每台100kW/200kWh、
  50%初始SOC、10%保留、95%充放电效率、0空载有功损耗的研究假设；DSS是唯一容量来源。
- 123节点原来两台三相Delta电池标为2.4kV，现按接入母线的4.16kV线电压定义；单相Wye仍为2.4kV。
- 34/123原脚本引用的坐标文件不在仓库中。静态模型移除无效BusCoords指令，不伪造坐标；
  原生 `coord_defined` 保持false，展示布局不被解释为真实地理位置。
- 储能、功率限幅、绕组选择和时间推进完全复用DSSSession；NativeStorage每成功区间更新一次。
- VVC默认24个3600秒区间，即一天；可通过data.step_seconds与max_episode_steps明确改变。
  合成场景最多一天；更长外部文件必须提供连续且有单位的实际时轴。

RegControl按原生清单逐个绑定指定Transformer/winding；只设置Tap，不修改NumTaps。
IEEE13现在是2电容、3个单相调压器、1储能，共6个actor。旧运行记录的5个actor及旧观测/动作顺序
不能静默用于新环境。34与123分别有10与15个actor，设备数量不在配置中手写。

## 任务目标

```text
reward = voltage_reward - power_w * clip(loss_kW / fixed_base_load_kW, 0, 1)
         - cap_w * actual_cap_switches - reg_w * actual_tap_steps
         - dis_w * sum(actual_discharge_kW / rated_kW)
         - terminal_only(soc_w * sum(abs(final_SOC - initial_SOC)))
```

默认按每座母线的最高、最低相电压越限幅度计算电压奖励。采用线间电压时需单独绑定口径，见[算例库](vvc-case-library.md)。
损耗归一化基准固定为原生Load铭牌kW之和，不随当步动作、电压、价格改变。
机械成本按实际开关与原生档位数计量，终端SOC成本只在自然回合结束时计入。
DerVVC 继续使用其独立的DER/CMDP目标，不把两类任务合并为一套奖励开关。

VVC控制Capacitor、RegControl和Storage；overlays可加入固定出力PV等设备，但不因此新增PV控制actor。
需要主动PV/SVG协调时使用 `der_vvc` 任务。所有设备读取和固定PV天气输入仍由同一公共物理层执行。
默认协作基线共享全局观测和团队奖励。另有[局部观测](scale-local-obs.md)、[离散 MARL](discrete-marl-vvc.md) 和[连续储能](vvc-continuous-storage.md) 入口。

## 配置与数据

```powershell
python scripts/train.py --config configs/experiments/vvc_13bus_smoke.yaml
python scripts/train.py --config configs/experiments/vvc_34bus_smoke.yaml
python scripts/train.py --config configs/experiments/vvc_123bus_smoke.yaml
python scripts/train_centralized.py --config configs/experiments/vvc_13bus_smoke.yaml --steps 96
```

[VVCConfig](../envs/vvc/vvc/vvc_config.py) 定义设备动作、观测和奖励权重。通过 `env.data.load_scale` 和 `env.data.noise` 配置合成负荷倍率和噪声。训练父进程冻结[场景数据](../envs/grid_common/scenario.py)的路径及摘要，评估进程读取 validation 分片。没有光伏设备的电路不会因合成场景名含 `high_pv` 而产生光伏出力。

恢复模型同时检查task、observation_schema、action_schema、master/overlays、引擎及物理摘要。
HAPPO与SB3 PPO都已实际恢复并回放。旧检查点缺少清单或包含退役参数时会拒绝；不自动猜测映射。

## 验收

```bash
python scripts/check_runtime.py --train
python scripts/checks/check_vvc.py --train
python -m pytest -o addopts='' -q tests/test_vvc_physics.py tests/test_vvc_ieee34_native_reference.py
```

如需验证 CUDA，给检查命令添加 `--require-cuda`。下表为历史短训记录，当前算例的设备数量和观测结构以运行时物理清单为准。

| 案例 | 原生设备：电容/调压器/Storage | 双worker观测形状 | 实际训练及回放 |
| --- | --- | --- | --- |
| 13Bus | 2/3/1 | [2,6,54] | CPU/CUDA HAPPO各240步/10更新、各12个validation回合；PPO96步/4更新；两种模型各回放24步 |
| 34Bus | 2/6/2 | [2,10,113] | CPU HAPPO240步/10更新、12个validation回合；PPO96步/4更新；两种模型各回放24步 |
| 123Bus | 4/7/4 | [2,15,303] | 同34Bus |

每个案例还有固定控制/原生调压两种控制器各6种场景×24小时，双worker各26步跨自动reset。
报告保存网损kWh、主网交换kWh、PV kWh、相电压越限分钟、支路负载率、SOC及有功守恒残差。
三馈线最大残差小于4e-5kW，不放宽原50W验收限值。

IEEE34 对照最低电压约 0.767 p.u.，IEEE13 和 IEEE123 部分工况的支路负载率超过 1 p.u.。这些准静态仿真未建模设备延迟、寿命动态或暂态过程，短训练不能证明消除越限。报告默认写入 `results/validation/vvc/`。

## 大规模馈线

IEEE8500 与 PNNL 9500 用于[规模诊断](vvc-case-library.md)。9500 的平衡和不平衡变体在固定初始档位下，0.85 倍铭牌负荷的快照收敛且有越限，1.00 倍时首区间达到 100 次迭代仍未收敛。

求解失败时，环境终止回合、冻结观测并设置 `info["physical_failure"]`，使用 `divergence_penalty` 施加惩罚，默认值为 10,000。失败步不补零物理指标。恢复求解需重置环境。大系统可以设置 `observation_neighborhood` 为 1 到 4 跳，在可控设备母线和电源母线周围构造投影，并追加全网电压统计量。
