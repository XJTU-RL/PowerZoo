# 局部观测与大规模算例性能

## 运行基准

```bash
python scripts/benchmarks/benchmark_scale.py --cases 34Bus_PV 9500Node 9500Node_light --steps 12 --output results/scale.json
python -m pytest -o addopts="" -q tests/test_local_observation.py tests/test_scale_optimizations.py
```

使用 `UKMVLV_HVUG`、`UKMVLV_HVUG_light`、`SMARTDS_P4UDT4` 或 `SMARTDS_RDT1534` 前，先按[英国联合网络](uk-mvlv-import.md)和 [SMART-DS](smart-ds-import.md) 的说明取得外部模型。性能脚本使用固定动作，测量每步求解与状态读取耗时；策略前向仅用 2×64 MLP 作参考。内存计量是进程峰值，不宜按单个案例解释。

## 局部 actor 与集中 critic

VVC 和 DerVVC 支持两种观测组织方式。默认 `env.observation_mode=global`。设为 `local` 后，设备策略接收局部向量，集中 critic 保留团队状态。`observation_buses` 与 `observation_neighborhood` 是团队状态的两种互斥投影方式。电气网络始终整体求解。

- [局部观测](../envs/grid_common/control_env.py)包含设备母线相电压、邻域电压最小值、最大值、均值和高低越限比例，以及时间、回合进度和设备自身特征。`local_observation_neighborhood` 默认 1 跳。各设备特征统一为 7 个槽位。含设备类型编码后，各智能体观测统一为 23 维，启用外部组件时为 24 维。
- 设 `algo.share_param=group` 时，支持分组的 on-policy 训练器按观测和动作空间签名共享网络。检查点按局部观测结构及设备清单校验，不能仅凭维数匹配。
- 每个 worker 使用独立进程、DSS 上下文和临时模型。局部性测试分别扰动邻域内外电压，检查本地向量对邻域外扰动保持不变。
- `light_state_read` 默认关闭。启用后批量读取电压、精简设备注入并略过支路明细及全网平衡校验，对应指标为 `None`。需要完整物理账本时关闭此选项。对同一模型与动作序列，应核对完整模式与精简模式的观测和奖励。
- 同一会话在 reset 之间复用连接、相别、拓扑和铭牌，并重新读取储能状态和 PV 控制记忆。缓存依据模型摘要识别，不能绕过物理初始化。

## 短训练示例

```bash
python scripts/train.py --config configs/experiments/der_vvc_p4udt4_local_shorttrain.yaml \
  --set algo.share_param=group --set train.n_rollout_threads=2 \
  --set train.num_env_steps=480 --set device.cuda=false
```

该配置使用 SMART-DS 电路及 PowerZoo 合成时序。历史 CPU 短训中 6 台 PV 共用一个网络，480 步后保存检查点，末段相节点电压违规率为 5.61%。此结果只说明局部观测和参数共享可运行。若需按天留出原始逐设备时序，请使用 [SMART-DS 专用配置](smart-ds-import.md)。

## 历史性能对照

以下结果来自 Apple Silicon 10 核、Python 3.12.8、DSS-Python 0.15.7、C-API 0.14.5、Torch 2.9.1 的单进程顺序量测。单步统计剔除首次开销。差异受引擎、硬件与案例版本影响。

| 算例 | 单步：前 → 后 | read_state：前 → 后 | 构造：前 → 后 |
| --- | --- | --- | --- |
| 9500Node + light | 288 → **103 ms（-64%）** | 200 → 11.9 ms | 1.0 s → 1.0 s |
| UK + light | 4,095 → **1,435 ms（-65%）** | 2,865 → 116 ms | 15.4 → 11.4 s |
| rdt1534（补丁后） | 163 → 168 ms | 84 → 80 ms | **278 → 42 s（-85%）** |
| p4udt4（补丁后） | 3.8 → 3.9 ms | 2.0 → 2.1 ms | 10.0 → **4.4 s** |

前两行比较 `light_state_read`，后两行比较 SMART-DS 在编译时是否额外执行 35,040 步全年求解。rdt1534 的收益集中在初始化阶段。UK 的全量读取仍受逐元件写入和全网统计成本影响。以上结果未评价策略收敛、跨馈线泛化或整座变电站的训练能力。
