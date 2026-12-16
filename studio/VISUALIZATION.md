# Studio 通用实验回放

## 先用两个算例核对数据

在「多配网 → 通用实验回放」中打开「双网示例」，或在实验中心选择「导入通用网络与量测」。文件在浏览器本地解析，支持最大 64 MiB 的 JSON。可直接下载 [双网合成示例](examples/visualization.json) 修改。

1. 定位到第 1 秒。West 的 Storage.s 给母线注入 10 kW，East 同名设备从母线吸收 10 kW。两侧网络名、元件 ID 和控制者分别显示。切到第 2 秒，即使没有可选有功偏好，储能仍有读回功率。
2. 选 Line.main，在右上角拓扑选择支路或母线，两屏同步定位。在电压、两端 P/Q、负载率等实际存在的曲线中切换。光储还可选 SOC、目标、设定，关联了控制者的帧可查看奖励或信用。空白表示缺测，零保留为零。
3. 选择「单网录制对比」，从当前 Studio 服务读取已校验的候选、保持与可选第三条录制。从单网主页点击「同步对比」也可进入。使用录制文件，不读取手动控制会话中的临时修改。
4. 在原调频工作区载入有设备端口的轨迹，选中设备与配对后再进入「通用实验回放」。此时「当前调频对比」读取所有已载入运行的执行帧、网络、设备和附件，沿用选中的基准与对照。通用视图拥有自己的播放游标，返回时原工作区保持进入前的位置。调频的 0.02 秒测频曲线、PCC 到账窗口统计和机械提案仍在原工作区查看。没有单机端口的旧轨迹继续走原有回放。

两屏共用选中对象、镜头和执行时钟，支持时间轴、逐帧、倍速、首尾定位、峰值跳转和时序图拖动。时刻可不等距，绘制时不降采样。峰值取双方均有记录的最大绝对差，差值符号为对照减基准。通用视图使用全记录范围，调频专用统计仍按原实验条件计算。对比前由研究者核实工况、随机种子、设备身份、动作含义和奖励尺度。

## 全部运行对比

载入至少两条运行后，在双轨曲线下方查看当前元件的全部运行。表格随上方指标切换。每行显示本次运行的当前值、有效帧数，以及同一批执行帧上的均值、相对基准均差和平均绝对差。差值方向为该行减基准。点击非零峰值可将该行设为对照，暂停并定位到对应执行帧。峰值并列时取最早时刻。

- 每个指标分别取所有运行均有数值的帧，保留真实零值。若任意一条运行该指标全部缺测，各行共同帧统计均显示缺测。各运行的有效帧数和当前值仍可查阅。上方曲线只要求两侧配对，峰值可能与表格不同。
- 按执行帧等权统计整个记录，末帧也只计一帧。非均匀采样时不能解释为时间加权均值。缩放曲线不改变统计范围。调频的到账窗口和时间加权统计仍在原工作区查看。
- 「导出全部指标 CSV」按指标、运行各写一行，包含网络、设备、基准、来源、单位、有效帧数和差异统计。没有共同有效帧时统计值留空。有共同记录且差值全为零时峰值记 0，定位时刻留空。奖励和信用属于该帧关联的控制者，跨设备汇总前需要去重并核实含义。

## 如何为新研究生成文件

共享协议名为 `powerzoo.visualization.v1`。导出端可先在安装了本版 Contracts 的 Python 环境校验。

```python
import json
from pathlib import Path
from powerzoo.contracts.visualization import validate_visualization

doc = json.loads(Path("studio/examples/visualization.json").read_text(encoding="utf-8"))
validate_visualization(doc)
```

| 位置 | 内容 |
|---|---|
| schema | 固定协议名 |
| networks | 1–32 个网络，以网络名为键，每网提供 devices |
| devices | 1–1024 个元件，包含 1–256 条母线。键为 kind 加点号和本地编号，同网不允许大小写冲突 |
| kind 与 parents | Bus 无父端口，Line 和 Transformer 顺序连接两个不同母线。Load、Vsource、Storage、PVSystem、Generator、Capacitor 各接一条母线。所有接点必须在本网声明 |
| 额定字段 | 可选 max_kw、max_kwh、ramp_kw_s 均为非负数 |
| runs | 1–4 次运行，id 唯一，source 为 simulation、observed 或 synthetic。每次运行包含非空 frames，界面选其中两次对照 |
| frames | t_s 为从零或正数起算、严格递增的执行秒数。各运行执行轴逐点一致。可选 issued_s 不晚于执行，received_s 不早于执行。时间戳可为非等间隔 |
| frames[].networks | 与静态网络名集合一致。每网必有 readings，可为空。未观测元件可以省略，不能沿用上一拍 |
| readings[元件] | powers 按 parents 顺序，每端口为 [kW, kvar]。可选 voltage_pu 为相别或线间名称到标幺值的映射。soc 为 0–1 比例，loading_pu 为非负负载率，available_kw 为可用功率；closed、enabled、state 为布尔值 |
| 控制信息 | target_kw、set_kw、set_kvar 对应有功目标、执行有功和无功设定。agent_id 指向同网同帧的 agents。明确 null 表示规则控制，字段省略表示控制者未记录。active 仅表示当拍能否选择有功分配偏好 |
| agents[控制者] | observation 和 action 可为数字或一维数字数组。reward、credit 为可选数值。控制者可以关联多个设备，不能把其奖励按设备重复求和 |
| weather | 可选 cloud_pct、wind_deg、wind_mps、temp_c、poa_wm2、pv_kw、wind_kw。风向采用气象来向，风光数值是区域背景，不能代替设备端口量测 |

**符号和来源**　端口功率正值流入元件，负值流向母线。光储标签和光储曲线以注入为正，设备原始端口明细保留原符号。线路端口 1 的有功决定箭头方向。断开、停用、缺测或零有功时不画箭头。热图选取偏离 1 pu 最大的有效相。计量缺测可写 null。没有潮流求解时不能从 SOC、全网负载率或设备目标倒推支路潮流。文件声明的来源不构成测量认证。

**适用边界**　v1 用静态接线比较同一组网络，每拍可记录通断状态，不接受中途增删拓扑。主网独立机组与频率、气象预测、决策概率分布和奖励定义仍沿用[原有专用协议](EXPERIMENTS.md)。外部无支援频率不能解释为策略闭环效果，信用记录不证明反事实因果贡献。单网录制按原结算时间对齐，调频的设备目标是增量，光伏端口包含基态。未记录的控制者和分设备收益保持缺测。

## 开发边界

- [Python 校验](../powerzoo/contracts/visualization.py)只依赖标准库。[浏览器校验](web/visualization-contract.js)直接读取本地数据，跨语言测试使用相同的正反例。
- [数据适配](web/visualization-data.js)把新协议、单网录制和调频执行记录映射到共享视图。原实验版本与能力映射在 [feeder-protocol.js](web/feeder-protocol.js)。增加实验格式时先补解析和单位测试，避免在画布内按版本号分支。
- [共享地图图层](web/map-layers.js)承担支路拾取、流向和热图。[单线拓扑](web/schematic.js)、[设备面板](web/unit-series.js)、[配对曲线](web/paired-plot.js)和[播放时钟](web/playback-clock.js)可独立使用。单网保留原来的控制工具和每步 1.6 秒默认展示节奏。
- [交互组装](web/visualization.js)只负责选择、联动和呈现。设备、算法和研究统计保持独立。研究端拥有算法、实验条件、训练和科学结论，Studio 不更新控制器或重算潮流。

运行 `python scripts/checks/check_distribution_packages.py --viewer-only --chrome` 可从独立安装包验证上述通用入口。该检查使用合成数据与内置单网录制，不需要研究目录。
