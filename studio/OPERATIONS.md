# 配电沙盘的运行、校验和复现

本地候选，2026-12-14。底座为 main 的 `70bfd4a9` 与 Studio 的 `08ceea01`。两者已在任务分支合流。主线和 Studio 远端未更新。架构分工和后续任务见 [开发规格](SPEC.md)。

三馈线在线权重、分钟时序、区间事件、气象与设备耦合、隔离对照和本次压力结果见 [研究台手册](LAB.md)。下文的训练结果限于原 13Bus 验证集。

## 从源码运行

使用装有仓库依赖的 Python 3.10+，工作目录为仓库根目录。仅安装训练环境并且没有权重时，可以执行以下命令。

```powershell
python -m studio --backend opendss --workspace results/studio-active --port 8767
```

浏览器打开 [本机服务](http://127.0.0.1:8767/)。工作区是显式开启的可选功能。省略 `--workspace` 时所有建模修改只保存在会话中。仅查看历史录制用 `python -m studio --offline`。旧入口 `python -m envs.distribution_sandbox` 继续转到 Studio。

1. 在上方选择配电网络、算例版本和电源。版本与风光注入互相独立。34Bus、123Bus 暂只提供研究版。切换网络重新开始计时，同步已启用的天气输入。切回无风光时可在天气面板独立启用天气。
2. 左上角选择唯一控制器。页面默认原生自动。手动接管时保留当前位置，之后点击复位即可回到初始档位。默认初始位置的 API 与训练环境仍保持手动。历史回放是单独的只读工作区，退出后回到原会话。
3. 点「运行校验」查看同刻控制前后最低和最高电压、相点数、损耗及各设备。原生自动在当前时刻运行 OpenDSS 静态控制至动作完成，再固定实际档位和电容状态重建可复现工作点。无自动投切控制器的电容保持原状态，外控储能待机。策略和手动模式关闭原生自动调节。智能体面板列出全局观测、对应设备、原始输出、请求与应用、实测值及试算奖励。点击动作定位设备。一个动作的净贡献需另外做隔离试验，整组动作前后差不能分摊给单个智能体。
4. 预览不推进时钟。单步按当前已发布帧的指令结算一次储能，进入下个边界后再决策。点连跑按响应串行步进，再点停止。视觉暂停独立。保留最近 2,048 帧，运行校验按帧展示，研究台按物理秒展示，均包含零时间预览。滑动只读查看电压、越限、功率和 SOC。复位清空历史，撤销不重复推理。
5. 设备详情的「设备建模」可编辑固有属性，例如 Line.650632 的 NormAmps。手动和原生自动模式下，服务端校验有序补丁并在临时副本重编译、求解和回读。成功后写入 `<网络>-<版本>-<电源>.json` 并切到新模型的零时刻。策略模式下请先手动接管。模型指纹变化时原策略不可用。运行复位保留新参数。
6. 从外部编辑已经生成的 JSON 后点「重读文件」。文件内容与当前版本不符时拒绝覆盖，先重读再改。格式错误应先修复该 JSON。点「恢复系统默认」将该组合的补丁列表清空。其余组合和原始 DSS 均不修改。文件按网络、版本、电源共享，多个会话分别运行。文件写入采用同目录替换和摘要冲突检查，本机单服务进程串行访问，不提供跨服务分布式锁。

```json
{
  "schema": 1,
  "base": "使用该工作区生成的原模型 SHA-256",
  "changes": [{"id":"Line.650632","values":{"NormAmps":530}}]
}
```

## 来源和校验口径

- 本仓库可追溯到 `a3324cd8` 的历史文件就有四项恒功率负荷，无法据此推断当时的修改意图。研究版保留原输入及储能。13Bus 输入对照版从已校验的研究版副本重建 [DSS-Extensions 参考文件](https://github.com/dss-extensions/electricdss-tst/blob/9767d88cf8e7092e7d4132c8e93f15dfa5535f54/Version8/Distrib/IEEETestCases/13Bus/IEEE13Nodeckt.dss) 的有效电气命令。646、652 用 Model 2，692、611 用 Model 5，去掉研究储能，设置 60 Hz、调压器组名并去掉双绕组无效参数。使用仓库本地 LineCodes 与坐标，求解时机统一交给会话。未宣称上游工程、配套文件和版本逐字节一致。
- 去除注释、统一空白与 bank 字段顺序、将内嵌 Solve 移到外部后，核对了 83 条有效输入。独立 DSS 上下文与对照版原生控制的最大相电压差 1.92×10⁻⁹ pu、最大支路电流差 1.09×10⁻⁵ A、网损差 9.12×10⁻⁷ kW 以内。核对门限分别为 2×10⁻⁶ pu、10⁻³ A 和 10⁻³ kW。未测的相不补零。
- 本轮 13Bus 研究版手动初始最低电压 0.903352、损耗 115.7545 kW。原生自动后档位 25 / 22 / 25，最低 0.959654、最高 1.056048，损耗 113.7780 kW，RG60 的 A 和 C 仍高于 1.05 pu。对照版相应最低 0.960843，损耗 112.3914 kW。34Bus 自动后最低 0.893063，123Bus 为 0.979213。自动控制不保证全部满足限制。
- 区分铭牌、倍率和天气作用后的请求、实际端口吸收与电网进口。低压下实际供电降低不能直接作为节能收益。有功平衡残差按进口减去网络损耗与单端负荷、储能、电源和电容的吸收功率之和计算。额定来源分用户工程核验声明 A、标准引用 B、本地实验假设 C、原 13Bus 求解器默认 400 A 的 D 和未核实。其他网络不按数值猜测出处。负载率用于参考，不能据此确定工程合规。
- 天气序列在内核中按种子、物理时刻或导入的时区与质量标记产生。拓扑只决定接收方。风机复用主线的功率曲线组件，示例额定风速 12 m/s，切入和切出分别为 3 和 25 m/s。未输入空气密度时采用该组件默认值。光伏调用 OpenDSS 曲线，负荷响应须显式开启。未建模的环境量不计入收益。

## 复现合成策略

在新结果目录运行，已有同名 PPO 目录将拒绝覆盖。权重与场景缓存只保留在本机 results 中。只加载可信检查点，浏览器不能指定路径。

```powershell
python scripts/train.py --config configs/experiments/vvc_13bus_smoke.yaml --algo happo --exp-name studio13 --set train.n_rollout_threads=4 --set train.num_env_steps=48000 --set train.eval_interval=50 --set train.save_interval=50 --set train.log_interval=10 --set model.lr=0.001 --set model.critic_lr=0.001 --set algo.ppo_epoch=5 --set algo.critic_epoch=5 --set algo.entropy_coef=0.003
python scripts/benchmarks/train_distribution_ppo.py --output results/studio-ppo-grid
python scripts/benchmarks/train_distribution_ppo.py --refine results/studio-ppo-grid/ppo-96000.zip --output results/studio-ppo-refine
$run = (Get-ChildItem results/vvc/13Bus/happo/studio13 -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
$h = Join-Path $run 'models/checkpoint_episode_500'
$p = 'results/studio-ppo-refine/ppo-124800.zip'
python scripts/benchmarks/benchmark_distribution_control.py --happo $run --ppo results/studio-ppo-grid --output results/validation-grid.json
python scripts/benchmarks/benchmark_distribution_control.py --happo $run --ppo results/studio-ppo-refine --output results/validation-final.json
python scripts/benchmarks/benchmark_distribution_control.py --happo $run --ppo results/studio-ppo-refine --split test --output results/test-final.json
python scripts/checks/check_studio_control.py --happo $h --ppo $p --output results/control-evidence
python -m studio --backend opendss --port 8767 --workspace results/studio-active --happo $h --ppo $p
```

**在线预览与训练的观测时点不同。** Studio 在新边界先加载该时刻的负荷、重算电压，再调用策略。训练环境在收到动作后才加载对应区间的数据。结算后返回的观测中，进度已递增，负荷和电压仍来自刚结束的区间。初始帧编码校验仅检查同一物理帧的编码。即使奖励各分项计算一致，也不能据此认定后续策略输入、动作或闭环轨迹相同。

[两步阶跃回归](../tests/test_studio_observation_timing.py)在 13Bus 上给三组负荷设置相同的合成阶跃。探针在第一组倍率大于 0.85 时输出电容器 1 的动作 1，否则输出 0。初次决策时两端倍率均为 1.0、动作均为 1。一小时后两端进度均为 1/24，在线端已看到 0.7 和重算后的电压，输出 0。训练端仍看到 1.0 和上一区间的结算电压，输出 1，第二次结算后才看到 0.7。该测试用于识别信息时点差异，不评价已训练权重。

训练和评估使用 13Bus 研究版合成场景，种子 0，1 小时一步，12 个训练日与另外 12 个验证日。HAPPO 使用仓库前馈六智能体配置和上方覆盖参数。集中式 SB3 PPO 使用仓库的环境、动作适配和权重绑定，网络为 64 / 64、初始 log_std 为 −1.8，每 480 步更新 5 轮，每批 120，具体算法参数以训练脚本为准。旧基线第一组 PPO 48,000 步在验证日 288 步全部越限，未启用。迁移后旧 PPO 因 VVC 新增 components 字段未通过环境摘要验证。新底座按第二组方案重训，最终策略参数摘要与整合前相同。加载时校验绑定和 54 维观测重建。PPO 在绑定的训练环境中加载，仅将冻结策略的 predict 用于同模型、同数据清单的独立验证分片。

| 方法 | 验证日平均回报 | 有任一电压越限的步数 / 288 |
|---|---:|---:|
| 保持初始状态 | −2.963 | 136 |
| OpenDSS 原生 | 未定义 | 28 |
| HAPPO 48,000 步 | −2.619 | 20 |
| 集中式 PPO 96,000 步 | −2.920 | 0 |

以上验证未出现物理求解失败。回报含动作和损耗惩罚，越限步数仅计电压。HAPPO 最后三个常规检查点平均回报相同，优于第一检查点 −19.21，但在 0.4、0.7、1.0、1.2 倍输入下输出相同，存在固定动作风险。PPO 最后三个检查点越限步数 67、18、0，仍有波动。沙盘全网 1.0 倍的静态压力点并非这组时序样本，全手动中性初态切 HAPPO 后最低 0.91978 pu，仍越限。两者仅供研究演示，尚无多种子收敛和热约束合规结论。

## 第二阶段与保留测试集

在 96,000 步的权重上将学习率降至 0.00003，保持同一训练输入和设备语义，另存 105,600、115,200、124,800 步检查点。三次独立验证的平均回报分别为 −2.917、−2.951、−2.924，极差约为绝对均值的 1.17%，每次均 0 / 288 步越限、0 次物理失败。按本次实验的连续三次验证平均回报相对极差小于 5% 且无潮流失败的条件，达到单种子局部稳定。对照脚本不在测试集挑选权重，`--split test` 只读各方法最后一个检查点。

| 冻结方法 | 12 个保留合成测试日平均回报 | 电压越限步数 / 288 | 求解失败 |
|---|---:|---:|---:|
| 保持 | −3.234 | 141 | 0 |
| 原生自动 | 未定义 | 32 | 0 |
| HAPPO 48,000 | −2.767 | 25 | 0 |
| PPO 124,800 | −3.023 | 0 | 0 |

当前示例选用第二阶段最终 PPO。控制前全网 1.0 倍、无天气、储能初始 SOC 的静态工况下，切手动并复位，再切该 PPO，最低电压 0.92695 pu，14 个相点越限。合成测试日中的零越限不覆盖这个压力点。额外把 HAPPO 训练负荷系数提高至 1.35 的独立试验运行 28,800 步，同系数验证仍有 288 / 288 步越限，已排除。该组输入不同，不能直接与表格排序。

在仓库根目录运行 `python scripts/checks/check_distribution_packages.py` 可独立验证打包边界。录制示例使用 `python scripts/eval.py --config configs/experiments/vvc_13bus_smoke.yaml --checkpoint $h --episodes 1 --compare-baseline hold --sandbox --output results/paired`，再运行 `python -m studio --offline --replay results/paired/sandbox.json.gz`。
