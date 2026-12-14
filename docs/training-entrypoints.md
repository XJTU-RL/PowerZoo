# 训练、评估与回放

在仓库根目录启动。先按控制方式选入口，再用[配置指南](configuration.md)检查参数和来源。

| 目标 | 入口 | 适用范围 |
| --- | --- | --- |
| 同步多智能体训练 | `scripts/train.py` | VVC、DerVVC、DSR、District、单配网 LFC |
| 集中控制 | `scripts/train_centralized.py` | VVC、DerVVC、DSR、District、CBESS |
| 固定权重或规则评估 | `scripts/eval.py` | VVC、DerVVC、DSR、District |
| 三馈线联合调频 | [Research API](research-api.md) | 一台 IEEE9 主网同时连接 IEEE34、IEEE13 和 IEEE37，研究仓提供调度策略与信用分配 |

## 同步训练

```bash
python scripts/train.py --config configs/experiments/vvc_13bus_smoke.yaml --validate-config
python scripts/train.py --config configs/experiments/vvc_13bus_smoke.yaml
```

第一行只检查配置。对能力目录中声明的 VVC 多智能体组合，入口额外执行静态预检，正式启动时再核对设备布局。第二行会运行 CPU HAPPO 短训练。用 `python scripts/checks/check_training.py` 可分别检查四类纯 OpenDSS 任务的训练链路。

单配网 LFC 通过 `configs/experiments/lfc_13bus_ohasac_quickstart.yaml` 选择 OHASAC。启动前按 [LFC 环境说明](../envs/lfc/README.md)准备 MATLAB、Simulink 和匹配的 Python Engine。

## 集中控制

```bash
python scripts/train_centralized.py --backend sb3_ppo --config configs/experiments/vvc_13bus_smoke.yaml --steps 240 --output results/vvc-ppo
```

SB3 PPO、SAC、TD3 的可用组合由[后端检查](../utils/single_agent/backends.py)决定。SAC 和 TD3 要求有界连续向量动作，不能用于 DSR 离散动作。LDCPPO 仅用于 CBESS，并要求三项约束成本。恢复 LDCPPO 使用 `--resume`，`--steps` 包括已完成步数。冻结评估使用 `--evaluate` 并明确指定 `--output`。CBESS 的训练和验证剖面、数据摘要以及检查点格式见[集中控制说明](../utils/single_agent/README.md)。

## 独立评估

```bash
python scripts/eval.py --config configs/experiments/vvc_13bus_smoke.yaml --baseline hold --compare-baseline all_high --episodes 1 --output results/eval-vvc
```

使用新输出目录，查看 `eval_ledger.json` 与 `eval_episodes.csv`。评估学习策略时，将 `--baseline hold` 换成 `--checkpoint` 和模型路径。多智能体模型传目录，SB3 模型传 ZIP 并用 `--backend` 指定对应后端。用 `--split` 选择数据划分。相同工况的对照组使用 `--compare-baseline`。VVC 单回合检查点与 hold 对照可加 `--sandbox` 导出[沙盘回放](../envs/distribution_sandbox/README.md)。

解读结果时，VVC 要核对相电压或线间电压口径，DerVVC 要区分越限与奖励成本，DSR 要检查动作掩码及失电节点，District 要分别核对分区潮流和费用。短训练与同工况重放只检验运行链路，研究结论还需独立留出评估。

## 接入新任务或策略

- [环境注册表](../utils/environment_registry.py)定义配置类、包装器、进程策略和交互方式。包装器接收 `(config, rank=None)`，同步多智能体环境的 `reset` 返回三项，`step` 返回六项。CBESS 只走集中控制。
- [训练准备](../utils/training_setup.py)在启动前确定实际种子，为 VVC、DerVVC、DSR 和 District 绑定数据清单与摘要。配置字典负责进程传输和快照，worker 内按类型构造环境配置。
- 受信任的外部研究算法可用 `--plugin 模块名:注册函数` 接入。评估时同样加载插件，并为冻结权重提供 `replay_loader`。复用平台能力及注册扩展的规则见[平台开发指南](platform-development-guide.md)。
