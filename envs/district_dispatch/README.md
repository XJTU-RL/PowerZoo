# `envs/district_dispatch` — 多区域 DER 协同调度

面向多供电区域（如 34Bus 3-Zone）的分布式电源协同调度场景，各区域智能体基于真实交流潮流与区域电表计量协同管理本地光伏、储能与无功设备。

## 场景特性

- **物理底座**：直接使用 `envs/grid_common/session.py`（`DSSSession`）与 `scenario.py`；
- **真实区域计量**：`core/metering.py` 直接读取区域联络线与设备实测有功/无功，无虚拟功率交换或重复 SOC 状态；
- **任务目标**：平衡购电/售电经济性、联络线约束与电压安全（详见 `docs/district-physics.md`）。

## 快速启动

```bash
python scripts/train.py --config configs/experiments/district_dispatch_smoke.yaml --validate-config
python scripts/train.py --config configs/experiments/district_dispatch_smoke.yaml
```
