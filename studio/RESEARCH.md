# 设备与天气研究协议 v1

## 快速复现实验

在 PowerZoo 的运行环境、任务工作区根目录运行。使用本机回环地址。网页看 [操作说明](README.md)，无界面对照使用下列命令。输出使用独占创建，重复实验请改用新文件名。

```powershell
python -m studio --port 8772
python -m studio.study --case 13Bus 34Bus 123Bus --weather studio/examples/weather.json --output results/weather-run.jsonl
python -m studio.study --case 13Bus --weather studio/examples/weather.json --plan studio/examples/campus.json --commands studio/examples/dispatch.json --output results/campus-run.jsonl
```

第一批在三个**风光扩展**网络施加同一序列。第二批只改 13Bus，新增三绕组变压器、储能和负荷，外加逐区间动作。对照中多个因素同时变化，不能把所有差异归给储能。若要单独考察储能控制，在同一模型和天气下去掉 `--commands` 再跑一组。示例均用合成输入，未引入实测数据或训练权重。

浏览器选择 **13Bus → 风光·天气驱动**，在母线的 **设备建模 → 加载方案** 打开 [campus.json](examples/campus.json)，再在天气面板载入 [weather.json](examples/weather.json)。顺序很重要，重建模型会从零时刻重置运行状态。批量命令 [dispatch.json](examples/dispatch.json) 供命令行使用。也可以在网页手动设置 Storage.bat，先请求 50 kW 单步，再请求 −50 kW 单步。

模型文件的 base 绑定原始输入文件及风光 overlay 的字节摘要。示例按本机 Windows 输入生成。不同换行、额外文件或模型版本可能导致拒绝导入。先核对来源和拓扑，按以下步骤在目标网络重新建立并保存方案，不跳过摘要检查。

## 分工与替换边界

PowerZoo Core 提供配置、网络建模、动作与约束、会话和时间协议、状态量测、评估与训练。当前配电潮流和原生设备状态由 OpenDSS C-API 计算。设备级建模负责实例、接线、铭牌、控制能力、观测和验证。所有编辑只写入临时模型。保持原始 DSS 和训练配置不变。

| 边界 | 输入与职责 |
|---|---|
| `device_data.py`、`scenarios.py` | Python 标准库。绕组与曲线校验、能量残差、天气物化与校验、风功率假设和分类负荷倍率 |
| `adapters/powerzoo.py`、`modeling.py`、`equipment.py` | 真实编译和同解读取。原生命令、游标、设备变量和单位转换留在适配层 |
| `adapters/simulation.py` | 独立会话、事务恢复、预览、步进、约束与结算。只通过现有配置创建后端 |
| `study.study(factory, networks, series, plan, commands)` | 显式注入建模工厂，按编号输出区间。复用网页的输入校验与求解，不导入物理引擎 |
| `web/` | 接收参数能力表与动态帧，静态模型、动态指令、实验序列分离。页面不解析任何物理引擎脚本 |

替换后端时，由入口提供工厂，接收 network、weather、plan，返回可关闭会话。实现 `description()`、`run("scenario", series=...)`、`run("preview", key=..., value=...)`、`run("step")` 和 `close()` 即可接批量实验。完整网页另需模型事务、帧号、撤销、属性等服务契约。新适配器只声明能物理支持的字段，能力不匹配时显式拒绝。求解器分辨率、控制时序、功率正方向、SOC 定义与电压基准未核对前，不跨引擎比较。当前仅 OpenDSS 接过真实电网，替身测试只证明工厂可替换。

## 一次设备建设周期

1. 在 13Bus 的 Bus.675 选三相配电变压器，命名 campus。新设备仅允许已有 ABC 三相母线作一次侧，生成独立的 campus_lv 与 campus_aux 低压母线。双绕组只生成前者。名称冲突时拒绝，避免在两个带电节点间隐式并联。此模板只支持 Δ/Y 或 Δ/Y/Y，副边均为 0.48 kV。
2. 为 Transformer.campus 设置三绕组容量 [600,400,200] kVA、电阻 [0.4,0.5,0.7] % 和初始分接比 [1,1.00625,1]。额定电压按原生语义，三相为线电压，单相为绕组两端电压。数组顺序与端口一致。当前实验允许在初始铭牌 ±20% 内修改额定电压，分接比按各绕组上下限和档数取离散值。总负载损耗率与前两绕组电阻和联动，同次编辑只指定一种。XHL、XHT、XLT 分别对应 1–2、1–3、2–3，按第一绕组 kVA 基准的百分数填写。调压器运行控制仍操作其执行绕组。
3. 在 campus_aux 添加三相 Load.lab，在 campus_lv 添加三相 Storage.bat。装置额定值为 50 kW、50 kVA、100 kWh，初始 50%、保留 10%、充放电效率各 95%。打开逆变器曲线示例。每行填写直流功率相对额定 kVA 的比例与逆变器效率，独立生成 XYCurve，再读回所有点。横轴从 0 到 1 严格递增，纵轴限 0.5–1，2–16 点。当前仅支持非递减效率并要求充电映射可逆，拒绝可能产生非物理解的下降段。曲线与电芯效率分开。
4. 通过临时副本编译，检查预期 ID、联动属性和曲线回读，求解成功后替换会话。变压器端口流入为正，绕组负载率取各相峰值电流除以该绕组额定电流，中性线不计。原生 LossesByType 的负载与空载分量由 W 转为 kW，二者已计入总损耗，不再相加到网损中。三端分别使用各自 P 驱动流向。
5. 储能运行指令以交流侧放电为正。放电可用直流功率上限为高于保留线的电量乘放电效率再除区间小时数，曲线按直流功率 / kVA 插值并限制在定义域内，再受项目已有约束。充电沿用项目的保守能量上限。实际损耗从同一解的 kWTotalLosses、kWInvLosses、kWChDchLosses、kWIdlingLosses 读取，直流功率取 DCkW。禁止用指令代替实测。
6. 预览不推进时间。单步前保存区间损耗，原生 FinishTimeStep 只调用一次。残差为末电量减初电量，加交流送出电量和总损耗电量。自定义曲线缺失总损耗或残差绝对值超过 max(0.00001 kWh, 额定 kWh × 1e−7) 时拒绝发布。当前工况和刚结算区间分栏显示。撤销可回到前一工况，撤回建模可逐项删除，恢复原模型清空方案。不能通过控制覆盖原始输入。

原生属性参考 [Transformer](https://dss-extensions.org/dss-format/Transformer.html) 与 [Storage](https://dss-extensions.org/dss-format/Storage.html)。取值范围、曲线限制和模板为本实现的实验选择。新类型需另验独立原生解、联动读回、非法输入、失败恢复、跨会话隔离和原始文件摘要。

## 天气输入 powerzoo.weather/1

[结构定义](examples/weather.schema.json) 使用 JSON Schema 2020-12，[完整样例](examples/weather.json) 可直接导入。先检查结构，再用 `WeatherSeries(data, step_s)` 做时序和来源校验。标准库即可完成运行时校验，禁止缺列、未知字段、非有限量和隐式填零。

| 顶层字段 | 约束 |
|---|---|
| schema | 固定为 `powerzoo.weather/1` |
| kind、site、source | synthetic、observed、forecast 或 reanalysis，站点与来源必须非空。外部数据要在 source 记录数据集版本、测风高度、辐照平面和预处理依据，另保留转换脚本与许可 |
| start、step_s | 起点格式 `2026-01-01T00:00:00+08:00`，整点、固定时区偏移。本期三个案例均为 3600 秒。输入在外部对齐时区和采样口径，不跨夏令时自动补点 |
| columns、samples | 下表固定列序。连续 N+1 行定义 N 个区间，N 为 1–168。网页文件上限 63 kB。左端样本在区间内保持，最后一行只用于终点预览，禁止外推或循环 |
| settings | synthetic 可含 Weather 的生成参数。外部数据仅允许 schedule、cycle、sunrise、sunset。已物化的列始终优先，载入后不二次衰减、扰动或推算温度 |

| 列 | 数据口径 |
|---|---|
| offset_s | 从 0 开始，严格等于行号 × step_s |
| poa_w_m2 | 组件平面有效辐照 0–1200 W/m²，送光伏前转为 kW/m² |
| air_c、wind_m_s | 环境温度 −20–50 °C，轮毂高度风速 0–35 m/s |
| wind_from_deg、cloud_pct、rain_mm_h | 正北为 0°，顺时针来风 0–359°，云量 0–100%，降水强度 0–80 mm/h |
| panel_c | 组件温度 −50–110 °C，直接送光伏温度特性 |
| quality | 每行与 kind 一致，外部已插补行填 imputed。缺测须在数据处理阶段显式解决，不能留空。来源标签由提供者声明，不等于本项目核验过真实性 |

### 气象 CSV 导入 v1 约定

入口模块 `studio/weather_csv.py`（命令行 `python -m studio.weather_csv`）和沙盘面板均直接映射至 `powerzoo.weather/1`，不新建第二套气象 schema。合成小样例见 [weather_sample.csv](examples/weather_sample.csv)（非真实观测）。

- **必填列**：`timestamp`（整点 ISO-8601；若行内无时区偏移必须显式提供 `tz_offset`，禁止静默猜测）、辐照（`poa_w_m2` 或 `poa_kw_m2`）、气温（`air_c`、`air_k` 或 `air_f`）、风速（`wind_m_s`、`wind_km_h` 或 `wind_mph`）。同一物理量禁止重复列，未登记单位或列名一律报错。
- **可选列与纯视觉边界**：`panel_c`/`panel_k`/`panel_f`（省略时按 `air_c + 0.03 × poa_w_m2` 派生）、`quality`（须为当前 `kind` 或 `imputed`）；`wind_from_deg`、`cloud_pct`、`rain_mm_h` 仅作画面显示，绝不进入潮流求解。
- **缺测策略**：默认 `missing="reject"` 直接拒绝空值/`NA`/`nan`；显式选择 `missing="interpolate"` 时仅对内部缺测做线性插补并强制将该行 `quality` 标为 `imputed`，首末边界行缺测一律拒绝。
- **连续性与终点**：时间必须严格递增且步长为 3600 s，重复或断档报错；最后一行仅用于终点预览，不计入有效区间。

### 合成与物理响应

- 手动设置 sun、ambient、speed 为中心。随机扰动分别使用对称三角分布，最大幅度为 400 W/m²、6 °C、6 m/s 乘 spread/100。按 seed 和区间编号生成。相邻平滑取权重 p=persistence/200，使用 (1−p)×本期扰动+p×前期扰动，再裁到范围。平滑会降低方差，不是经拟合的气象随机过程。
- 日照周期启用后，在 sunrise 至 sunset 间按半正弦缩放，其余时段为零。云量衰减系数为 1−0.75×(cloud/100)³。组件温度示例为环境温度加 0.03×有效辐照。风速 3 m/s 切入、12 m/s 达额定、25 m/s 切出，中间按风速立方插值。光伏由原生温度与逆变器曲线求解，风机通过 Generator 有功设定参与潮流。调度值和端口实发分别记录。
- schedule 可开启负荷倍率。按负荷有功相对本网络最大值分组，时段、温度斜率见 `studio.scenarios.PROFILES`。类别没有经过实际用户调查。风向和雨强只影响场景。未建模线路动态热额定、降雨故障、风场尾流或空间气象差异。
- 网页导出人工工况时，从零时刻生成 24 个区间，使用虚拟日期与固定 +08:00 偏移。滑块需先预览。载入序列按当前仿真时间索引读取，重新比较建议先复位。图表两纵轴分别对应辐照和风速，光标只表示当前边界。动画暂停不改变序列。

## 批量记录 powerzoo.study/1

每行是独立 JSON。每个 case 行含网络、模型与气象 SHA-256、求解器版本、静态描述、方案、完整气象和可选 commands。模型摘要校验物理输入字节。天气摘要使用 `studio.scenarios.digest` 对完整 JSON 按键排序并规范化整数型浮点，再做 UTF-8 SHA-256。不同网络的同源对照应核对天气摘要和时钟，模型摘要允许不同。另记录代码提交和运行环境，禁止仅凭版本号认定同一实验。

每个 interval 行含 frame（左端点、自洽读数与请求、物理秒数）、settlement（本区间请求、应用、实测及储能 energy）、end_s（右端点秒数）。grid 为进口 kW/kvar，losses 为网络损耗 kW/kvar，元件 powers 按各端口流入为正。缺少可用量时保留空值或省略能力。电压 pu、电流 A、SOC 比例、总储能损耗 kW 与电网支路损耗分开核算。统计电量需将功率乘区间小时数。每个文件只在所有网络完成后写入 complete 行，缺少它的文件属于未完成运行。

commands 为 N 个映射，每个 ID 对应已有手动控制，单位和范围见 model.controls。未提供的 ID 保持上一请求。每个区间按 ID 排序逐条零时间预览，确认后只推进一次。全网与单负荷不能同时指定。模型方案限单个 network。输入或求解失败立即停止，避免跳帧造成不等长轨迹被当作完整样本。

## 本机复核

在 Windows、Python 3.10.22、DSS C-API 0.14.5 / DSS-Python 0.15.7 下运行以上两个命令。合成天气摘要 `6857fcb2da4b6260cae8847eb2430a8d657da08071543d18a8256c72b40eda9a`。以下数据只用于核对本次计算，不能解释为实际能耗、优劣排名或研究结论。

| 工况 | 收敛区间 | 净进口 kWh | 网络有功损耗 kWh |
|---|---:|---:|---:|
| 13Bus 风光 | 24 | 56095.798 | 1576.288 |
| 34Bus 风光 | 24 | 25215.846 | 2059.928 |
| 123Bus 风光 | 24 | 51742.242 | 1122.329 |
| 13Bus 园区方案，储能待机 | 24 | 56869.912 | 1636.585 |
| 13Bus 园区方案与动作 | 24 | 56852.317 | 1636.436 |

同一园区模型和天气下，动作组比待机组少进口约 17.595 kWh，但终点储能量分别为 10.814 与 50.000 kWh。两组终端 SOC 不同，不能据此宣称节能。比较策略时应匹配初末 SOC 或单独核算库存变化。

园区储能首区间请求放电 50 kW，实际交流送出约 36.48 kWh，总损耗约 3.52 kWh，剩余 10 kWh。下一区间吸收约 50 kWh，剩余约 55.60 kWh。24 区间总损耗 22.7055 kWh，最大绝对能量残差 4.80×10⁻¹⁴ kWh。两次运行输出文件逐字节一致。另用独立 DSS 上下文对照原生 13Bus 加同一园区的端口功率（绝对容差 1e−5 kW/kvar）、网侧功率（1e−4 kW/kvar）、损耗与末电量（1e−6 kW 或 kWh）。

[三绕组](../docs/assets/studio/windings.jpg) · [效率曲线](../docs/assets/studio/curve.jpg) · [区间结算](../docs/assets/studio/energy.jpg) · [阵雨](../docs/assets/studio/showers.jpg) · [天气序列](../docs/assets/studio/sequence.jpg)
