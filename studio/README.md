# PowerZoo Studio

[运行与策略验收](OPERATIONS.md) · [组件架构与依赖](../powerzoo/ARCHITECTURE.md) · [开发交接表](PROGRESS.md)

设备建设、天气数据和无界面批量实验请看 [研究协议与复现步骤](RESEARCH.md)。[园区模型](examples/campus.json)、[天气输入](examples/weather.json) 和 [储能指令](examples/dispatch.json) 可直接用于文档中的 13Bus 示例。

先读 [规格](SPEC.md) 和 [交接表](PROGRESS.md)。源码根目录下运行 `python -m studio --port 8767`，浏览器打开 http://127.0.0.1:8767/ 。手动模式需要 PowerZoo 的运行环境。`python -m envs.distribution_sandbox` 仍可用。

## 单独开发和分发

```powershell
python -m studio --offline --port 8768
python -m pip wheel ./powerzoo/contracts ./studio --no-deps --wheel-dir results/studio-wheel
```

独立安装播放器和协议两个 wheel 即可回放。两者均仅需 Python 3.10+ 标准库。具备已安装的配电后端时可用 `python -m studio --backend opendss --data-root <算例根目录>` 实时求解，详见架构文档。平台包与 Studio 1.2 现在可共用同一环境。网页静态模块由同源服务提供，无 CDN 依赖。默认只监听回环地址。

## 兼容与验证

录制继续使用 `scripts/eval.py --sandbox`，具体命令见[运行说明](OPERATIONS.md)。更新分发前在干净目录安装 wheel 并验证播放。开发时重新加载页面即可更新网页模块，修改 Python 后需重启服务。

## 在线实验

**[分相反事实诊断与试算报告](DIAGNOSIS.md)** · 从母线详情进入「逐台试算」，按相比较调档、投切、储能、SVG、风光、负荷和网络参数，轮播查看支路电流响应。

1. 顶部切换网络和电源工况。原生、风电与风光均支持 13Bus、34Bus 和 123Bus。123Bus 临时风机接 67，光伏接 300，均为三相 4.16 kV，默认容量 600 / 400 kVA，光伏峰值 360 kW。布局按编译后的实际邻接关系计算，导线端点遵循端子清单。初始视野按密度省略文字，点清单可逐个定位。Sw7、Sw8 依照文件中通往独立 OPEN 母线的短线求解，不能把名称解释成真实断口。
2. 点右上角 **天气与电源**，切到风光模式。勾选 **日照随时刻变化** 和 **启用分时负荷与温度响应**，设置起始小时，点击预览。日照按 可调的日出日落时刻（默认 6–18 时）缩放含扰动的日照峰值，再按云量衰减，午夜归零。单步按 1 h 区间更新，窗光强弱由建筑负荷实测有功与铭牌的比例驱动。天气、建筑用途及照明均为示例假设。
3. 点 **图层** 切换电压、损耗和三相不平衡度。母线色值取偏离 1 pu 最远的有效相，非相电压平均。支路损耗单位 kW。电压不平衡度为 100 × |V₂| / |V₁|，序分量来自同一解的 OpenDSS 接口。灰色表示缺量或不适用，不推定合规。点击前十名定位。
   - [母线告警图](../docs/assets/studio/bus-alerts.jpg) 默认标出异常相别与状态。缩小时 ↓ 表示低压、↑ 表示高压、断表示断开、? 表示缺测。图层中的「异常母线 · 相别与原因」可单独关闭。悬停查看各相阈值与偏差，右上角告警清单可按低压、高压、断开、失电或缺测检索。
   - [点击母线](../docs/assets/studio/bus-reason.jpg) 可追踪越限最严重一相的来电侧。仅比较同一帧、同电压基准、同相的闭合线路，两端该导体有功均须超过 0.01 kW 且方向一致。显示本端电压幅值减来电侧电压幅值，点击编号可跳转。缺少可靠的端口数据时省略。单帧差值不能确定故障根因。
4. 点母线 → **设备建模** → 选模板、相别和小写英文名 → **接入并求解**。例如在 675 新增园区储能 `park1`。接入后点设备详情中的 **设备建模**，联改额定功率、容量和效率。也可编辑原设备。所有修改在副本上重编译，成功后运行历史从零开始。**复位** 仅复位运行状态，**撤回建模** 和 **恢复原模型** 操作模型方案。切换算例前点击 **保存 JSON**。加载时需相同网络、工况和基线指纹，最多 64 条修改。
5. 点 **模型回放**，底部选择当前显示的策略，左侧选择对照策略。内置 HAPPO、IPPO 各在 CPU 上短训 240 步，验证分片同一合成场景，共 24 个区间。保持基线复用配对评估的 hold。只说明链路可运行，不能据此评价算法优劣。
6. 选择 HAPPO 第 1 帧，点击 batt1，设为 0 kW 并点击 **隔离求解**。当前地图与详情显示试验结果，左栏保留原轨迹，切换时刻或 **退出试验** 恢复原结果。每次从录制中的负荷指令、控制请求及上一帧末 SOC（首帧取原始初值）重建，复现校验涵盖全网相电压、SOC、档位和开关状态（绝对容差 1e-7），以及进口与网损（1e-4 kW/kvar）。只有复现通过才替换一条储能、电容或调压指令，再独立结算。只试算一个区间，不推断未来模型会怎样行动。
7. 风光工况下点光伏阵列 → **设备建模**，分别编辑 **组件温度曲线**（组件温度 °C、Pmpp 倍率）和 **逆变器效率曲线**（直流功率 / 逆变器 kVA、效率）。两条曲线各生成独立的 XYCurve，只替换本设备的引用，平台共享曲线不变。详情的 **功率路径** 给出组件直流、温度倍率、逆变效率和期望与实测交流；工作点落在曲线定义域外时标注外推，实测低于期望时区分额定限幅与并网点电压越限。重建模型从零时刻开始，天气设置需要重新预览。

### 自行生成两路录制

在仓库根目录运行。两次短训均使用现有 smoke 配置，结果只写入 results。

```powershell
$cfg = "configs/experiments/vvc_13bus_smoke.yaml"
foreach ($algo in "happo","ippo") {
    python scripts/train.py --config $cfg --algo $algo
    $run = Get-ChildItem "results/vvc/13Bus/$algo/win13bus" -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    python scripts/eval.py --config $cfg --algo $algo --checkpoint "$($run.FullName)/models" --episodes 1 --compare-baseline hold --sandbox --output "results/$algo"
}
python -m studio --port 8771 --replay results/happo/sandbox.json.gz --compare-replay results/ippo/sandbox.json.gz
```

第二路可省略。元数据、物理模型、时钟和逐步负荷不一致会拒绝配对。旧版录制仍能单路对照 hold，缺少输入时不提供反事实。手动场景与回放分开，切换手动网络不会重新绑定策略。反事实只支持与本机配置匹配的 VVC 原生场景。自定义模型需要独立训练和评估。

### 新设备与属性扩展

| 接入点 | 文件及职责 |
|---|---|
| 数值参数 | `adapters/modeling.py` 的 FIELDS 定义可写原生名、单位和实验范围，read_fields 在求解前保留编译值。OpenDSS 底层联动字段需在 compile_plan 同组保留，verify_model 校验编译读回。 |
| 专用结构 | `adapters/matrices.py` 和 `web/modeling.js` 示范线路 R/X/C 矩阵。输入按端口 1 导体顺序的下三角展开。电阻、电容须半正定，三个矩阵一起写回并保留长度单位。每次修改仅作用于目标线路，不修改共享 LineCode。 |
| 新增实例 | TEMPLATES 登记负荷、储能、电容与变压器。前三类使用单端星形接入，三相变压器由 equipment.py 专门创建独立副边。相别和基准电压来自实际母线。 |
| 曲线 | `device_data.py` 的 check_temperature_curve、check_efficiency_curve 规定坐标与覆盖范围，`modeling.py` 的 edit_pv_curves 生成独立 XYCurve 并替换 P-TCurve、EffCurve；`web/equipment.js` 的 CURVE_SPECS 提供编辑器的坐标与文案。坐标与范围见[研究协议](RESEARCH.md#光伏曲线的坐标范围与插值)。 |
| 全新类型 | 对接原生设备发现、DSSSession 能力及同帧读数，补充 `adapters/mapping.py`、`simulation.py` 的控制描述和请求映射，再完善 `web/art.js`、`scene.js` 与详情。新类型必须有真实模型和对拍，不能只换一张图标。 |

当前普通属性编辑覆盖负荷、储能、电容、线路、变压器、调压控制器、电源、风机和光伏。原生模型未启用自动控制时，调压器控制参数的变化不会自动调档。开放范围见注册表。支持双绕组与三绕组变压器、储能逆变器曲线以及光伏温度与效率曲线。任意重接线、四绕组以上模板和其他类型模板需继续按规格接入。

[验收与下一步](PROGRESS.md)

## 可选的 PowerZoo Assets

从 PowerZoo 根目录启动带外部资源的版本。两个模块独立发布时只需把 JSON 包及同名校验文件放在本地，给 --assets 传入其位置。省略该选项仍可使用默认设备模板与美术。

```powershell
python -S assets/pack.py --output results/assets/microcity-1.0.0.json
python -m studio --port 8771 --assets results/assets/microcity-1.0.0.json
```

打开 http://127.0.0.1:8771/ ，在图层面板选择 **秋日街区** 或 **滨海蓝湾**。在 675 母线选择 **储能 → 园区储能 · 500 kWh**，填入 `campus`，接入后可在新设备的建模面板继续自定义。该预设的初始电量 70%，对应 350 kWh。撤回一次会同时移除实例和预设。加载器只接收声明数据，外部资源不能扩张服务端可编辑字段。离线包可使用配色，建模需在线物理适配器。

### 多配网协同调频

启动离线播放器，点击「多配网 ↗」或访问同端口的 /multifeeder。初始为未求解的合成演示。选择主网看三站合计，点击配网岛或站名进入站内沙盘。拖动平移、滚轮缩放，通过设备列表、接入母线搜索或角色按钮定位设备。点击「返回三站」、按 Esc 或浏览器返回可回到总览。机器人表示控制角色，浮动不表示动作。站级连线表示控制关系，不能据此读取电气拓扑或潮流。

「导入轨迹」在浏览器本地读取三馈线研究的单条 JSONL 或 JSONL.GZ，首尾为 manifest 与 complete。仅支持 IEEE34、IEEE13、IEEE37，支持旧版逐秒 hold 和新版分时钟记录，文件及解压后各不超过 64 MiB，最多 3600 帧。请先独立核对归档回执。读取失败保留原轨迹。

旧版逐秒轨迹的曲线可点击定位。功率对应 write_s，测频对应 frequency[0]。CSV 导出全时段各站请求、PCC 相对基线实交、瞬时正欠交、储能实发合计与光伏实发（含基态），缺测设备留空。瞬时正欠交单位 kW，不能直接当作协议中的 Wh 指标。此页未估计反事实信用或策略优劣。

### 50 Hz 分时钟回放

导入 `powerzoo.lfc.display.v1` 后，主网按文件显示三机等值惯量中心频率（COI）或原生 Bus8 测频。R5.3 此次核对的三条记录均为等值结果。固定比例、按能力重新分配、本地下垂和无支援是控制方法标签，不代表训练成果。容量、增益、延时和扰动读取自文件，未提供的参数不沿用其他案例。

- 100 秒内保留全部 5001 个频率点和 1000 段功率。滑块和前后键按 0.02 秒移动。点击最低频率定位全局最低点，点击实交峰值定位当前范围内最大有符号实交。并列时取最早时刻。切换站点保留游标。
- 功率按 0.1 秒左闭右开区间保持。100 秒末点仅有频率，界面注明功率沿用最后一段。派单周期为 0.2 秒，执行和主网接收按记录显示。扰动期平均实交按各功率段与扰动窗口的重叠时长加权。
- IEEE34、IEEE13、IEEE37 分别接入 Bus8、Bus6、Bus5。站内是代表馈线接线示意。站级储能、执行后 SOC、光伏实发及相对基线增量不能分摊到图中单机。仅有 fleet_scale 总倍率时无法确定各站副本数。
- 界面功率用 MW。CSV 按功率段每站一行，保留 kW 和段首频率，SOC 为比例，缺测留空。PCC 实交为相对基线的变化，减少进口为正。方向缺口取请求绝对值减去请求方向上的实交，负值截为零。零请求时缺口为零，实交记入 residual_kw。完整测频序列仍在原文件的 frequency_trace 中。

解析回归运行 `node --test tests/studio_holds.mjs`。

旧版站内采用研究三站的静态接线目录，生成方式见 [目录重建脚本](../scripts/cases/feeder_catalog.py)。位置是示意布局。IEEE34 和 IEEE13 展示相电压，IEEE37 按 AB、BC、CA 展示线电压。储能实发和执行后 SOC 按研究设备编号映射，光伏实发含基态。线路及变压器绕组显示轨迹中的负载率。合成演示仅含站级示例，无法读出设备量测。仅支持既定接线的回放，不执行在线建模或重新求解。
