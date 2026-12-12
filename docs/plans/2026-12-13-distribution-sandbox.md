# 配电沙盘 · 从 OpenDSS 到可操作的微缩街区

基线为 60ee8933（#94）。首版只面向仓库检出下的 IEEE 13Bus，运行在 CPU，操作不依赖训练器、GPU、模型权重、前端构建或外网。

```powershell
python -m envs.distribution_sandbox
# 浏览器打开 http://127.0.0.1:8765/
python -m pytest tests/test_distribution_sandbox.py -o addopts="" -q
```

## 一、已核实的边界

ConfigLoader.load 解析 configs/experiments/vvc_13bus_smoke.yaml，经 configs/systems/13Bus.yaml 落到 node_systems/13Bus/network.dss。只取模型、步长 3600 s 和电压约束 0.95–1.05 pu。以铭牌负荷和初始档位运行，禁用原生自动调档，不导入训练场景曲线。原生静态手动解有低压，SourceBus 进口约 3440.55 kW，网损约 115.75 kW。

编译得到 16 母线、39 个原生元件。12 条 Line 与 5 台 Transformer 是支路，另有电源 1、负荷 15、电容 2、储能 1、关联控制器 3。编号只作标识。每个原生 ID 保留大小写，母线用 Bus. 前缀。下表列出映射示例。

|对象|连接与形体|交互和量测|
|---|---|---|
|Vsource.source / Transformer.sub|SourceBus 电源站、通往 650 的主变|进口取电路总功率的反号|
|Transformer.reg1 ↔ RegControl.reg1|650.1 → rg60.1，另两相各一套|监测绕组和执行绕组分别取自 discover，此处均为 2。索引 0–32 映射 0.9–1.1，步长 0.00625。控制器不重复计流|
|Line.671692|671 → 692 原生 Switch|开断逐导体，按端口 1 正向画箭头|
|Load.634a/b/c，Load.646|三栋同址分相建筑，另有跨 2、3 节点的单相三角形负荷|端子、导体顺序和相数独立展示|
|Capacitor.cap1 / cap2|675 三相、611 C 相柜|0 切除、1 投入|
|Storage.batt1|680 三相集装箱|100 kW / 200 kWh，初始 50%，保留 10%，充放效率各 95%|
|Generator.wind|独立临时 overlay，680.1.2.3、4.16 kV、三相、600 kVA|风电示例为恒 PQ 模型 1，固定状态，0–600 kW、Q=0，人工假设。电压超出模型范围时以端口实测为准。无气象或机电动态|

## 二、架构与事务

- envs/distribution_sandbox/ 下由 __main__.py 装配 HTTP、配置和 DSSSession。仅绑定 127.0.0.1，固定资源清单，同源 JSON 命令，随机会话号与期望帧号，单线程串行调用原生库。关闭页释放，闲置回收。临时副本内叠加发电机，沿用模型文件哈希，原算例没有风机。
- simulation.py 持有受限输入、时间和 SOC 历史。每次从隔离会话 reset 后重建确定工况，所有可变输入全量写入。预览仅 solve；单步执行 begin_interval → apply → solve → finish_interval 一次，再以新时刻和新 SOC 重新限幅求解当前帧。区间实交另存。失败不提交版本或历史，撤销重算前一状态。只允许静态手动控制。负荷按铭牌 P、Q 同比例 0–2 倍（展示实验范围，全网设置覆盖各台），储能正放负充，服从 devices.prepare 的能量限幅。浏览器不能发送 DSS 文本或路径。
- mapping.py 编译清单与同帧采集。静态描述含模型指纹、坐标、端子、相序、额定值、关联、控制范围。动态帧只调用一次完整 read_state，复用 GridState 的分相电压、支路、总损耗、注入和 SOC。补读同解缺少的导体和端口、档位、电容状态，线间电压复用 session 的相量差。原生属性按需按键读取，读取后下次操作必重编译。端口 P/Q 为流入正，设备发出和主网进口为正，负荷指令为消耗正，电流 A，功率 kW/kvar，电压相对中性点 pu，线间 pu 以 √3 倍相基准归一。有效零保留，缺测为 null，无法求解的整帧拒绝发布。
- web/ 是浏览器原生 ES 模块。固定正交轴测相机投影程序化三维顶点，Canvas 2D 按深度绘制可见面与软阴影，分离缓存背景与动态层。固定视角便于对齐文字、引线和点击区域，避免 WebGL 驱动与额外依赖。坐标取 DSS 加载的 IEEE13Node_BusXY.csv，保留原值，等序拉开短跨距，缺坐标从邻接位置确定性补齐。装饰不参与计算。
- 保留 render_common 和 VVC / SmartGrid 的 Gradio、Plotly 入口及旧设计的录制分析边界。DeviceManualOverride 使用训练动作空间，DeviceEpisodeRunner 绑定环境和策略，assemble_snapshot 额外读状态且不能恢复全部负荷、相量。multi_session 快照未覆盖通用 Generator、所有控制队列与开断。独立沙盘只共享会话、拓扑、量测和设备规则，不改模型绑定、奖励或 checkpoint。

## 三、浏览与验证

滚轮、双指缩放或拖动，清单搜索、点选和定位互通。共址设备分开布置，引线连接真实母线。面板查看核心状态与差值，再检索原生属性、端子和相量。暂停仅冻结动画。只在提交时求解，箭头按端口 1 的有功改变方向及速度，近零停止。电压按相标色，结合 reachable_phases 分辨电源不可达与零电压。线路采用 measurements.line_loading 的最大相电流除 NormalAmps，变压器分绕组。预警默认 80% 可调，超过 100% 用加粗条纹。13Bus 线路读回 400 A，未在本地线路编码核实额定来源，颜色仅提示相对模型值，不能作工程合规结论。

先比对清单与独立 DSS 上下文，再测负荷、档位、电容、风电逆流、储能预览与区间、缺测和失败回滚。浏览器确认图形点击、清单、同帧比较与复位。核对输入摘要。物理验收和浏览器记录见文末。

## 四、演进与回滚

1. 13Bus 可执行闭环优先。撤回时停本机服务并移除独立模块、测试与文档节点，不迁移任何训练数据。
2. 34Bus 先对拍仓库原生参考与坐标缺口，校准线路额定证据、各控制器监测/执行绕组。123Bus 增加分区、并行支路布线、缩放聚合与按视口拾取，先验证开关孤岛和多级电容再授权控制。动态控制或带记忆器件需改为从区间日志重演或完整状态检查点。
3. 训练侧只订阅已完成的带版本 GridState 与 action_schema / actuator、模型指纹、观测口径；轻量状态缺支路时声明缺测。独立进程有界队列可丢展示帧，不阻塞训练。历史按静态指纹加时序帧和失败事件存储，索引定位；旧 NPZ 缺字段不推断，只有可核对输入和状态的区间允许独立反事实分支。

## 五、本机候选验收 · 2026-12-13

在任务工作区根目录运行。PowerShell 若默认 python 指向 LibreOffice，先激活 powerzoo-win 环境，或用本机环境的 python.exe 完整路径替代命令中的 python。主服务只需项目已有的配置和物理依赖。Ctrl+C 停止前台服务。页面正常离开会通知释放，浏览器崩溃时后端 30 分钟无操作回收。上限 16 个独立会话，每个最多撤销 100 步。复位清空撤销栈，切换算例重开会话。

### 操作与截图

- [首屏全景](../assets/distribution-sandbox/overview.jpg) 中从主网沿箭头查看线路，红底母线有越限相。点工具栏「图层」调预警或开分相显示，点告警列出异常对象。「设备清单」搜 634，可逐台定位 634a、634b、634c。点击柜体或楼房打开详情，展开原生属性后可检索名称、值及 DSS 的单位说明。母线为拓扑对象，显示其坐标、相基准、相量幅值和关联元件。
- 点「全网负荷」，把 [1.00 倍](../assets/distribution-sandbox/before.jpg) 改为 [1.15 倍](../assets/distribution-sandbox/after.jpg)，点「预览当前工况」。括号显示相对上帧之差。「工况对比」可固定参考；取消固定后恢复上一帧对比。单台负荷可用同样的方法改倍率。
- 搜索 [Storage.batt1](../assets/distribution-sandbox/battery.jpg)，输入 +40 并预览两次，再点「单步 1 h」。预览始终为 0 s、50%；步进后为 3600 s、28.9474%，刚结束区间交付约 40 kW，当前帧继续按 40 kW 请求时只允许约 36 kW。初态请求 +100 kW 则限至 76 kW。负数为充电。暂停图标只停动画。
- 上方选风电扩展示例，搜 [Generator.wind](../assets/distribution-sandbox/wind.jpg)，改至 450 kW。查看 [Line.671680 反送](../assets/distribution-sandbox/reverse.jpg)，首端从接近零变为 −449.5394 kW，进口降至 2995.1785 kW。切回原生后逐项复现基线。模型 SHA-256 在详情的「模型来源与映射」中，本机原生为 `3ea5c76cd2ba073e024dc963f95be4d0876f67ef531bc150107729224d15b0e8`，扩展为 `7b64c18d63fb2d6e8e1eb3beaa5fe22c78f2bcf9be1ae16f6cad2c0420026292`。哈希覆盖临时目录被复制的输入文件，行尾转换会改变指纹。

### 物理结果与判据

|量测|原生 1.00|全网 1.15|
|---|---:|---:|
|主网进口 kW|3440.5495|3896.5202|
|611 C 相 pu|0.903352|0.885937|
|Line.650632 最大相电流 A|596.524|685.008|
|该线相对模型电流|149.13%|171.25%|
|有功网损 kW|115.7545|152.1057|

全网面板的最大支路电流还包括变压器各绕组，因此与指定线路不同。初态有 13 条母线至少一相异常，按模型读数 3 条支路重载、4 条超过 100%，含变压器。按 0 起算档位，RegControl.reg1 从 16 调至 18，执行绕组实测 Tap=1.0125；随后切除 cap1，进口无功由1756.16 增至 2291.96 kvar。

独立 C-API NewContext 在另一份模型副本中求解，直接设置 Loads.kW/kvar 和求解选项。测试逐个核对所有母线、元件、节点序、端子和可读属性键。两档全网负荷下，相与线间电压绝对容差 1e-7 pu，端口及导体功率、导体电流、电路进口和损耗绝对容差 1e-4 kW/kvar/A。另核对风电工况进口。输入哈希覆盖 13Bus 整个目录及两份 YAML，测试前后一致。未用训练器，也没有把人工风电设定视为观测数据。

受控故障测试在私有副本上将 MaxIterations 限为 1，真实求解未收敛，帧号与旧帧保持不变，恢复迭代预算后读回原属性并复现原解。另一测试只在私有副本置 NormAmps=0、断开 Line.671692，分别得到未评级、675 三相断开。缺失、零值和断开分类另有函数测试。浏览器拒绝越界储能请求，保留并标识上次有效帧。

### 验证命令与性能边界

```powershell
python -m pip check
python scripts/check_runtime.py --train
python scripts/check_runtime.py --train --require-cuda
python -m pytest tests/ -o addopts="" -q -rs
python scripts/check_repo_conventions.py
git diff --check
# 可选，在已启动服务的另一个终端运行，验收工具使用 playwright 和本机 Chrome
python scripts/check_distribution_sandbox_browser.py --output results/sandbox-check
```

- Windows、Python 3.10.22、DSS-Python 0.15.7。沙盘 9 项通过，全仓 803 通过、27 跳过（外部算例、Ausgrid 剖面、仿真服务器开关、PettingZoo 测试依赖）。pytest 在导入 dss_python_backend 时打印 Windows 0xe0465043；单独执行 `python -X faulthandler -c "import dss"` 可复现，进程与全仓测试均退出 0。未调整原生依赖。pip check、CPU/CUDA 运行时检查通过；HAPPO 24 步仅验证既有路径。
- Chrome 158.0.8127.108 无头，1440×900，已启动的本地服务。55 个对象的场景锚点逐个用鼠标点击并核对 ID，另测缩放、平移、同址搜索、属性、手控、撤销、固定参考、复位、切换与恢复。首帧 258.9 ms（导航起至绘图提交、面板更新，不含 Python 启动与屏幕合成）。20 次在 1.00 和 1.15 倍间交替的预览，从点击到同帧提交中位 13.8 ms、P95 14.6 ms。3 秒静置动画的 requestAnimationFrame 回调约 144.2 Hz，不能据此推断实际显示器呈现帧率或其他设备性能。触控手势未用实体触屏验证。
- 仅为本机候选验收。现阶段只支持该静态算例与风电 overlay，图层采用固定视角，开关只读。训练观测、自动控制接管、时序回放和更大馈线留至后续阶段。
