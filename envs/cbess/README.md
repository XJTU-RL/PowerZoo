# `envs/cbess` — 集中式多储能协调（PISTG-LDCPPO 复现）

IEEE 33 节点配电网中 4 组集中式电池储能（CBESS）与 26 处分布式电源协调控制场景，对应论文 PISTG-LDCPPO 的集中式安全强化学习（CMDP）复现。

## 场景特性

- **交互模式**：`interaction="centralized"`，仅通过集中式入口（`scripts/train_centralized.py` / `utils/centralized_cli.py --backend ldcppo`）消费，不走同步 MARL worker；
- **物理底座**：基于 `envs/grid_common/session.py`（`DSSSession`），每回合 288 步 × 5 分钟；
- **约束通道**：输出电压偏差（`VD`）、电压越限（`VN`）、线路过载（`LO`）三类约束成本。

## 快速启动

```bash
python scripts/train_centralized.py --config configs/experiments/cbess_ldcppo_quickstart.yaml
```

详细实验记录与偏离说明见 `docs/pistg-repro-results.md` 与 `docs/pistg-repro-deviations.md`。
