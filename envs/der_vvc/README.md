# `envs/der_vvc` — 含分布式能源的约束调压与经济消纳（DER-VVC）

面向高渗透率分布式能源配电网的约束强化学习（CMDP）电压无功与有功消纳控制任务，与经典机械调压场景 `envs/vvc` 共享 `envs/grid_common` 物理底座，专注于 DER 主动支撑与安全约束优化。

## 与 `envs/vvc` 的核心差异

- **可控 DER 覆盖更广**：除调压器、电容器、储能外，支持光伏（`PVSystem` `pq` / `q_only` 控制）、静态无功发生器（`SVG`）以及通过 `grid_common/components/` 即插即用接入的分布式风电机组（`wind_turbine`，`pq` 有功削减 + 无功控制）；
- **CMDP / Lagrangian 奖励体系**（`rewards/vvc_reward.py`、`rewards/lagrangian.py`）：将节点电压安全建模为约束成本，主奖励聚焦网损、DER 消纳与动作平滑，并支持拉格朗日乘子自适应更新；
- **多数据源支持**：支持合成气象/负荷时序、SMART-DS 真实逐设备时序以及组件级独立外生风速源。

## 快速启动

```bash
# 34 节点光伏合成时序冒烟
python scripts/train.py --config configs/experiments/der_vvc_synthetic_smoke.yaml --validate-config

# IEEE 13 节点即插即用风机（680 母线 500 kW / 550 kVA，pq 控制）配置校验与基线回放
python scripts/train.py --config configs/experiments/der_vvc_13bus_wind_smoke.yaml --validate-config
python scripts/eval.py --config configs/experiments/der_vvc_13bus_wind_smoke.yaml --baseline hold --episodes 1

# 集中式单智能体入口（详见 single_agent/README.md）
python scripts/train_centralized.py --config configs/experiments/der_vvc_synthetic_smoke.yaml
```

更多数据契约与运行时细节见 `docs/der-vvc-data-runtime.md`。
