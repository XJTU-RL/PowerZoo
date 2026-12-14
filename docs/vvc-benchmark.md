# IEEE34 与 IEEE123 电压控制基准

[基准协议](../benchmarks/vvc.py)分别报告两条馈线在相同合成验证日上的表现。先比较同一馈线内相对保持策略的差值，不混排两个网络的原始回报。

## 运行

在已安装依赖的仓库根目录执行。输出必须使用新目录。无权重时也可以比较三种基线。

```bash
python scripts/benchmarks/benchmark_vvc.py --output results/vvc-validation
```

已有两套兼容权重时，分别把目录传给对应馈线。单个检查点也可以只用于其中一条馈线。

```bash
python scripts/benchmarks/benchmark_vvc.py --checkpoint-34 "$MODELS_34" --checkpoint-123 "$MODELS_123" --output results/vvc-checkpoints
```

| 方法 | 控制权限 |
|---|---|
| `hold` | 保持机械设备位置，作为同日配对参照 |
| `voltage_rule` | 根据监测电压调整电容和档位，遵守设备动作限制 |
| `native` | 使用 OpenDSS 原生控制，储能空闲。可能利用区间内反馈，不能当作相同观测下的学习策略 |
| 候选权重 | 在独立评估中冻结网络参数，按[回放契约](training-entrypoints.md)检查模型绑定 |

## 读结果

- `benchmark.json` 索引各馈线和各策略的结果。每个策略的 `eval_ledger.json` 记录数据来源、场景、时钟、有效分母和配对差异，`eval_episodes.csv` 给出逐日数据。
- `vvc-34-123-v1` 固定合成数据种子 2026，验证分片的八个日型依次使用 17 至 24 的复位种子。每个日型包含 24 个一小时间隔，相电压范围为 0.95 至 1.05 p.u.。
- 每项应完成 192 步。检查电压、损耗、平衡量测覆盖和最大绝对有功平衡误差（不超过 0.05 kW）。通过完整性检查后，仍须单独比较越限、能耗与设备动作。
- [IEEE34 固定动作参考](case-studies/vvc-ieee34/native-reference.md)用于校验设备映射和时钟。测量执行速度时另用[规模测试](scale-local-obs.md)。

## 短训练对照的边界

早期 CPU HAPPO 对照使用每馈线 240 个环境步、10 次更新后的检查点。下表记录有越限的有效步占比。两条馈线的短训策略都未优于保持策略。这组结果仅覆盖当时的权重与验证日，不能推断收敛表现。

| 馈线 | 保持位置 | 电压规则 | 原生控制 | 短训 HAPPO |
|---|---:|---:|---:|---:|
| IEEE34 | 94.27% | 94.27% | 47.92% | 98.44% |
| IEEE123 | 0.52% | 0.52% | 0.00% | 100.00% |
