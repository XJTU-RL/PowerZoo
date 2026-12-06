# 三馈线协同调频计量方法

本研究以一次完整联合仿真为计量单位。场景、学习预算、配对方法及支持核心假设的效应量门槛见 [STUDY_PROTOCOL.md](STUDY_PROTOCOL.md)。以下物理判据在比较学习臂及读取留出结果前固定。

## 主网时间与频率

IEEE9 模型额定 60 Hz。Bus8 以 0.2 s 为周期记录原生频率。以第一条慢指令签发前 2 s 窗内的有载采样均值为参考频率 $f_r$。扰动最早可与该指令同时发生。用原生日志独立重算并核对控制器读到的 $f_r$、每次读数的时间和值。所有读数必须早于当次决策，且距决策至多一个原生采样周期。

以 $t_e$、$t_r$ 分别表示扰动实际写入和移除的仿真时刻。共同观测终点为 $H=44$ s。按实测时间截断最后一个保持段。读取从 0 s 到 $H$ 的连续频率样本，要求各段的起止、报告到达时刻、回传来源和完整槽号均与仿真时钟相符。频率采样缺口、端点不足或无正向负荷扰动均使该回合失去评分资格。

| 指标 | 计算与判据 |
| --- | --- |
| 最低频率 `nadir_hz` | $t_e$ 后至 $H$ 的原生样本最小值，以 Hz 记录。并报首次达到最低点的绝对秒数及 $f_r-f_{min}$。 |
| 恢复时间 `recovery_s` | 回带要求 $\lvert f-f_r\rvert\le0.00005$ Hz。在扰动移除后，取最后一次离带之后的首个带内采样，要求至 $H$ 连续在带内至少 2 s。若频率在移除前已经回带并保持，取移除后第一个采样。记录从 $t_e$ 及从 $t_r$ 到入带时刻的两种秒数。 |
| 删失与未离带 | 观测期发生过离带，但最终带内段不足 2 s 或至 $H$ 仍在带外，标记 `right_censored`。全程均在带内，标记 `never_left_band`。两类的实际恢复秒数均为空。其余标为 `recovered`。配对汇总使用 `restricted_recovery_s`，恢复组取实测秒数，右删失组取 $H-t_e$，全程未离带组取 0，并分别报告各状态的回合数。 |
| 绝对频差积分 `iae_hz_s` | 在 $[t_e,H]$ 对 $\lvert f(t)-f_r\rvert$ 积分，单位 Hz·s。在相邻原生样本间线性插值，按写入时刻裁剪首段。相邻点跨越参考频率时在过零处拆段积分。 |

本模型有载工作点存在静差。恢复带宽与原有试验的频差量级相配，记录绝对 Hz 便于复核。第一拍动作与延迟后的首次可干预时刻可从 `policy`、`dispatch` 与 `hold` 记录回查。

## 请求、实交及未交付电量

每个慢决策按新鲜实测频差和预设下垂系数生成总需求 $D$，并执行幅值限幅。正式对比在限幅后将 $D\le0.05$ kW 的总需求置零，超过门槛时保留其数值。历史回合缺省门槛为 0。正式对比还从初始保持段至扰动写入当拍核对所有装置选用零动作，且各 PCC 相对工作点的有功变化不超过 0.005 kW。传输时延使本次写入的扰动最早在后续决策中可见。

同一条指令在签发后的下一快拍开始生效，覆盖两个保持段。计分器按签发时刻、有效期、报告来源和馈线 ID 对齐原始指令与每一快拍实际收到的请求，并独立复算 $D$。检查每条慢指令的总分配等于总需求和已报可用总能力中的较小者，各站分配均满足本站能力上界。

馈线 $i$ 的向上实交 $p_{ik}$ 为该站中性工作点 PCC 有功进口减去第 $k$ 拍原生实测进口，保留符号。使用原生 PCC 工作点一致性、实际设备动作和主网延迟接收的 P/Q 命令校验方向与时序。保持段与 $[t_e,H]$ 的重叠时长为 $\Delta t_k$。功率用 kW，因 1 kW·s 等于 1/3.6 Wh，所有能量按 $\Delta t_k/3.6$ 折算。记生效分配为 $q_{ik}$，$[z]_+ = \max(0,z)$。

| 输出 | 对所有保持段积分的功率量 |
| --- | --- |
| 逐站未交付之和 `unserved_wh`，主终点 | $\sum_i [q_{ik}-p_{ik}]_+$。每站独立累计，保留站名、峰值短缺及已分配、实交 Wh。 |
| 系统净欠交 `net_unserved_wh` | $[\sum_i q_{ik}-\sum_i p_{ik}]_+$。它度量同一拍经站间过交补偿后还剩多少欠交。 |
| 未分配总需求 `unallocated_wh` | $[D_k-\sum_i q_{ik}]_+$，$D_k$ 为该有效慢指令的原始下垂需求。当前拍无生效慢指令时取 0。 |
| 系统下垂总需求净缺口 `net_droop_shortfall_wh` | $[D_k-\sum_i p_{ik}]_+$。另报总下垂需求与总分配，供配对轨迹核对。 |

至少一条馈线在扰动写入后、有正请求的连续两个完整快拍上均欠交超过 0.05 kW，`under_delivery_observed` 取真。功率数值比对容差为 $10^{-8}$ kW。每站保留最长连续快拍数和首对槽号。欠交电量从零起逐拍积分，0.05 kW 只用于认定持续欠交。

## 配网越限

每拍读取实际执行动作的潮流量测。IEEE34 和 IEEE13 使用各存在线相的节点电压，IEEE37 三线三角形馈线按 AB、BC、CA 相间幅值及对应基值读数。三个独立电路分别核对 95、41、117 条电压通道，通道名应贯穿全回合。各站记录最小、最大 pu 和任一通道超出闭区间 [0.95, 1.05] pu 的实际保持秒数。全网越限时长取各站越限时间的并集。

热载率应用 OpenDSS 模型额定值。线路取各端各导体实测最大电流与 NormalAmps 之比。绕组同时检查分相电流比及端口视在功率与绕组额定 kVA 之比，取两者最大值。三相绕组额定电流为 $S_n/(\sqrt{3}U_n)$，单相为 $S_n/U_n$。对每拍所有投入运行的线路与绕组清点并重新核对峰值，热越限判据为载率大于 1.00001 pu，含 $10^{-5}$ pu 的数值容差。每站报告峰值与越限秒数，全网按时间并集统计。结论限定于模型内额定值。

新实验同时要求馈线电压清点和全时段线路、绕组热量测覆盖完整，`constraint_coverage_complete` 方可为真。历史档案若仅有热载率峰值，可读取已覆盖的峰值与局部计数，并标识清点状态；任一站缺少全时段热量测时，其全时段热峰值、越限秒数和全网热越限秒数均为空。

## 原始记录复算

研究运行器直接使用 `score_episode(frames, trace, ref_hz, event, cfg, dispatches=dispatches)`。对归档的单回合 `native.jsonl.gz` 可按下例复算。只有全部原始快拍、频率记录及完成标记齐备的回合才进入主表。运行收据另存原始压缩文件 SHA-256、执行版本、工况与权重标识。

```python
import gzip
import json
import sys
from research.lfc_dual_pcc.study_metrics import score_episode

with gzip.open(sys.argv[1], "rt", encoding="utf-8") as stream:
    rows = [json.loads(line) for line in stream]
manifest = rows[0]
assert manifest["phase"] == "manifest" and rows[-1]["phase"] == "complete"
frequency, = [row for row in rows if row["phase"] == "native_frequency"]
metrics = score_episode(
    [r for r in rows if r["phase"] == "hold"],
    frequency["samples"], frequency["reference_hz"],
    manifest["identity"]["case"]["event"], manifest["config"],
    dispatches=[r for r in rows if r["phase"] == "dispatch"],
)
print(json.dumps(metrics, indent=2, allow_nan=False))
```
