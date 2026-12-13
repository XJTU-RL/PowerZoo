# PowerZoo Studio 开发规格 v1.0

2026-12-13 · 基线为 PowerZoo #95 合并提交 `22e63165`。本文规定开发目标与验收方法，实际完成度以 [交接表](PROGRESS.md) 和当前 Git 树为准。原始实现证据见 [沙盘设计](../docs/plans/2026-12-13-distribution-sandbox.md)。从仓库根目录执行文中命令。

## 交给下一位 agent

1. 先读根目录 AGENTS.md、docs/development.md、本文和 PROGRESS.md。核对 `git status -sb`、`git worktree list`、`git log -5 --oneline`、`git fetch origin main` 和相关 PR。主工作区只读。已有未合并的依赖必须从交接表指明的代码提交接续，不能假定已在 main。
2. 领取一个依赖满足的任务 ID，记录负责人、起点 SHA 和目标文件。同一任务串行接手复用任务工作区。并行任务使用不同分支、独立 worktree，不能同时修改同一个工作区。不同机器间只交接已共享提交或明确的补丁，不依赖本机 results、缓存或运行中的服务。
3. 接口先行。生产方和消费方先用同一份小样本核对字段、单位、失败语义。新增字段需说明缺省值及旧录制兼容性。破坏性变更要升级协议版本并提供迁移与兼容测试。不得为某个 agent 复制物理计算。
4. 交付一个可运行的纵向功能并记录证据。并行开发时各自交付独立模块和测试，集成负责人统一修改公共入口、交接表、路线图。发生接口冲突时先记录具体冲突和影响的任务，再协调修改生产方及消费者。
5. 回归后按交接模板报告。候选通过、发起 PR、CI 通过、合并分别记录。新建 PR 和合并分别需要用户授权，之前 #95 的授权不延续。推送前核对账号。禁止改写历史。

## 目标及边界

将微缩城市沙盘作为同仓、可独立安装的产品演进。独立安装后可离线浏览回放。运行 PowerZoo 源码时，额外提供 OpenDSS 手动求解、策略评估导出与隔离试验。保留 `python -m envs.distribution_sandbox`、`scripts/eval.py --sandbox`、原始 13/34Bus 场景与版本 1 录制。优先稳定架构，然后交付四条可独立验收的功能。实时训练接管、故障恢复、拓扑编辑、其他求解器和大型资产分发留到后续。

| 责任边界 | 目录 | 可依赖 | 禁止 |
|---|---|---|---|
| 物理和策略 | envs/powergrid、evaluation | 项目已有实现 | 为画面改变动作、奖励、量测或训练参数 |
| 产品入口 | studio/__main__.py | 按模式装配服务与适配器 | 离线导入 DSS、Torch、训练配置 |
| 服务与协议 | studio/backend.py、contracts.py | 标准库、注入的会话工厂和实验函数 | 在 HTTP 处理器解析训练配置或计算潮流 |
| PowerZoo 适配 | studio/adapters/ | 物理会话、配置入口、协议 | 改原始算例、绕过模型绑定、重复结算 |
| 浏览器 | studio/web/ | 同源静态模块和版本化数据 | 任意命令、文件路径、模型反序列化、模拟求解 |
| 发布 | studio/pyproject.toml、README.md | 独立 wheel 和本地资产 | 把权重、工作区路径、缓存打入包 |

数据流为配置 → 独立会话 → 求解 → 一次完整 GridState 与同刻补充端口读数 → 协议 → 画面。训练侧只在显式导出时安装录制观察者。无 Studio 的常规训练与评估必须能运行。静态描述只随模型变化，屏幕刷新不得触发 DSS 求解。

## 协议与不变量

- 仅绑定 127.0.0.1。GET `/studio.json` 提供协议版本、可用网络与能力。POST `/api` 只接收白名单 JSON。新会话用 `{"op":"open","network":"13Bus","wind":false,"weather":false}`。响应含 token、model、frame。写操作携带 token 和当前 version。请求串行，旧版本、非法范围、NaN、未知字段和不支持的能力均返回清晰错误，不推进有效帧。关闭及超时释放 DSS 上下文。
- model 含 network、sha、master、overlays、step（秒）、limits（pu）、devices、controls。设备 ID 由原生类别与名称组成。parents 为母线 ID，nodes 为原生导体序列，xy 允许空，link 关联 RegControl 与 Transformer。控制器不重复计功率。
- frame 含 version、seconds、converged、grid、losses、load、readings、trace。grid 正为进口，powers 每端口按流入为正，单位 kW/kvar。current 单位 A，soc 是 0–1，储能指令放正充负。电压以相对中性点 pu 计，线间量另列。未测、断开、失电、零值分别处理。缺测不能填零。线路按模型 NormalAmps 着色，不推断铭牌合规性。
- 手动 preview 只重算当前时刻。step 仅结算一次区间后显示新时刻预览。回放帧是已完成区间的功率及末端 SOC，时间为 start_s + version × step。跳帧、动画暂停、策略切换不改变物理时钟。求解失败保留上次有效状态并明确标注。
- GET `/replay.json` 读取服务启动时指定的本地可信录制。保留 schema=1 的 model、meta、candidate、hold。允许可选扩展和第二路模型。缺输入的旧文件保留只读能力。POST `/experiment` 只能选择已加载的策略、区间、设备、受限动作。服务端从已验证的录制读取重建输入，不信任浏览器提供的电网状态。

## 实施顺序与可交付任务

`S00 → S10 → {S20, S30, S40, S50} → S60`。S40 内先做配对再做隔离求解。花括号内可由不同 agent 单独承担。每项都包含代码、验收、使用说明和回退路径。

### S10 · 产品边界与兼容

迁移服务、协议、前端和适配模块，原路径保留薄兼容入口。静态资源显式打包与白名单服务。支持独立 wheel、无外部依赖的 `python -m studio --offline` 和源码下的 `python -m studio`。验证隔离目录运行、旧录制、旧命令、原有测试和无训练依赖导入。回退单独迁移提交时同时恢复原路径和导入。

### S20 · 昼夜、天气与城市负荷

负责 adapters/weather.py 与 web 的光照模块。保留手动光照，新增可关闭的日照曲线和起始小时。按物理时刻更新夜色、晨昏、窗灯和风光读数。使用实际负荷功率驱动用电表现。复用现有分类、温度与种子扰动，同一输入重算可重复，夜间光伏归零。测试正午、夜间、跨日、撤销与手动关闭联动。通过关掉自动周期恢复原天气模式。

### S30 · 电压、损耗、三相不平衡

负责 web 独立分析模块。按帧读取母线分相电压、支路有功损耗和三相电压负序比，给出数值、单位、图例、排序与点击定位。相量不全、失电或正序近零必须显示不可用。数值与独立 OpenDSS 复数相量交叉核对，电压绝对误差 ≤1e-7 pu，损耗 ≤1e-4 kW，不平衡度 ≤1e-5 个百分点。色阶仅用于显示。切回默认负载率图层时保留原有箭头和告警。

### S40 · 多策略对照与反事实

负责 contracts.py 的录制扩展、adapters/record.py、隔离试验模块及 web/replay.js。同一物理模型、输入场景、起始时刻、步长、约束和评估协议下，允许切换两个真实冻结检查点与 hold。显示同刻指标及差值。混用不同算例、时间轴或输入要明确拒绝。禁止把模型名称当作权重身份。

单区间反事实从该策略这一时刻的区间起点出发。独立 DSS 副本中重建负荷、动作及储能状态，先复现原帧再覆盖一个受控动作。校验实际应用、SOC、方向、档位、越限、进口及网损差。记录复现容差，超差拒绝。不得写回原轨迹、主会话或训练器。明确不外推之后的策略决策。缺少重建输入时禁用。去除第二录制或使用离线模式可回退到只读。

### S50 · 123Bus 与自动布局

负责 adapters 中网络注册与 web 布局模块。走 `vvc_123bus_smoke.yaml` 配置链。基线实测 132 母线、126 线路、8 变压器、91 负荷、7 调压控制器、4 电容、4 储能和 1 电源，共 373 个对象，均无母线坐标。按拓扑确定性布置，处理并行边、共址、孤立分量和控制器。缩放分层，支持检索、定位和高亮。13/34Bus 保留原布局。原生与独立 OpenDSS 对拍，手动预览、步进、复位均测试，核验输入文件摘要。撤下注册项即可隔离新增网络。

### S60 · 集成与验收

集成负责人维护 __main__.py、backend.py、web/app.js、scene.js、index.html、style.css、兼容入口和文档。将独立模块接入交互链路。检查 GUI 模式切换，移动与桌面尺寸，浏览器控制台错误，原入口、只读回放、离线包与物理输入摘要。保留全景、设备和分析截图。记录硬件环境、样本数与实际耗时，避免把短训描述为策略性能证据。

## 合入前检查

```powershell
python -m pip wheel ./studio --no-deps --wheel-dir results/studio-wheel
python -m studio --port 8767
# 在另一个终端运行
python scripts/check_distribution_sandbox_browser.py --port 8767
python -m pytest tests/test_distribution_sandbox.py tests/test_sandbox_replay.py tests/test_studio.py -q -o addopts=""
python -m pip check
python scripts/check_runtime.py --train --require-cuda
python -m pytest tests/ -q -rs -o addopts=""
python scripts/check_repo_conventions.py
git diff --check
```

无 CUDA 时去掉 `--require-cuda` 并记录未验范围。Playwright 与 Chrome 仅供浏览器验收。新增独立功能的具体命令、真实数据与假设、失败原因和截图路径记录在交接表或其指向的验收文档。
