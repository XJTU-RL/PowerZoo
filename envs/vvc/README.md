# `envs/vvc` — 经典无功电压控制（VVC）

面向配电网传统调压设备（有载调压变压器 `RegControl`、并联电容器 `Capacitor`、分布式储能 `Storage`）的经典多智能体与集中式无功电压控制任务。

## 场景特性

- **仿真内核**：基于 `envs/grid_common/control_env.py`（`DeviceControlEnv`）与 `DSSSession`；
- **可控设备**：调压器分接头（离散）、电容器投切（二状态）、储能有功（离散或连续）；
- **任务目标**：抑制全网节点电压越限、降低有功网损、减少机械设备频繁动作；
- **内置对照**：支持 `step_native_reference()` 运行 OpenDSS 原生自动调压器/电容器参考基线；
- **适用算例**：IEEE 13 / 34 / 123 节点及 VVC 算例库（详见 `docs/vvc-physics.md` 与 `docs/vvc-case-library.md`）。

## 快速启动

```bash
# 配置预检
python scripts/train.py --config configs/experiments/vvc_13bus_smoke.yaml --validate-config

# MARL 训练冒烟
python scripts/train.py --config configs/experiments/vvc_13bus_smoke.yaml

# 固定策略独立回放与物理账本
python scripts/eval.py --config configs/experiments/vvc_13bus_smoke.yaml --baseline hold --compare-baseline native --episodes 1
```
