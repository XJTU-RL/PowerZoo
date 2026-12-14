# PowerZoo 文档

从仓库根目录运行命令。初次使用先读[安装与快速开始](../README.md)，再按任务选择入口。[脚本索引](../scripts/README.md)列出了全部命令的位置。

## 训练、评估与复现

| 需求 | 文档 |
|---|---|
| 配置、训练、恢复 | [配置参数](configuration.md) · [训练入口](training-entrypoints.md) · [Windows 环境](windows-runtime.md) |
| 多配网联合调频 | [Research API v1](research-api.md) · [IEEE34 与 IEEE123 工程核验](lfc-engineering-platform.md) · [IEEE123 开环标定](lfc-123-transfer-calibration.md) |
| 复现 OHASAC | [单配网与 IEEE9 联合仿真](lfc-ieee9-reproduction.md) |
| 经典电压无功控制 | [物理模型](vvc-physics.md) · [算例库](vvc-case-library.md) · [验收条件](vvc-acceptance-contract.md) |
| VVC 策略比较 | [离散动作](discrete-marl-vvc.md) · [连续储能](vvc-continuous-storage.md) · [双馈线基准](vvc-benchmark.md) · [IEEE34 固定动作参考](case-studies/vvc-ieee34/native-reference.md) |
| 分布式资源与区域调度 | [DerVVC 数据与运行](der-vvc-data-runtime.md) · [区域协同调度](district-physics.md) |
| 配电网恢复 | [DSR 拓扑、故障与恢复](dsr-physics.md) |
| 集中式储能协调 | [CBESS 模型](../envs/cbess/README.md) · [论文复现结果](pistg-repro-results.md) · [复现差异与依据](pistg-repro-deviations.md) |
| 大规模与外部算例 | [局部观测与性能](scale-local-obs.md) · [SMART-DS](smart-ds-import.md) · [UK MV-LV](uk-mvlv-import.md) |

## 演示与开发

- [交互演示](https://xjtu-rl.github.io/PowerZoo/)使用[预计算的稳态数据](showcase/data/README.md)。要在本地修改设备并重新求解，使用[配电沙盘](../envs/distribution_sandbox/README.md)。
- [研究项目分工](platform-development-guide.md)说明如何锁定平台、关联论文、导出案例。[独立研究模板](../templates/research-study-template/README.md)可用于新建研究仓。
- [参与开发](development.md) · [运行测试](../tests/README.md) · [开发路线图](development-roadmap.html) · [版本记录](../CHANGELOG.md)
