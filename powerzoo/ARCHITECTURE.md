# 配电模块独立开发契约

2026-12-14 本地候选。目标是同仓开发时也能检验拆仓后的依赖关系。`main` 保留公共训练环境、研究 API 和配置来源，Studio 作为消费方。所有可选适配器采用显式装配，禁止从训练器启动浏览器。物理求解由后端完成，Core 的职责是复用独立于求解器的领域规则。

| 交付物 | 负责人改动范围 | 允许的依赖与禁止事项 |
|---|---|---|
| PowerZoo | `powerzoo/api`、`envs/grid_common`、训练与评估 | 保留科研入口 `API_VERSION=1` 和原训练协议。普通训练不导入 Studio。指定回放导出时才加载录制适配器 |
| powerzoo-contracts | `powerzoo/contracts` | 仅标准库。描述实时会话、提供方、版本与只读录制校验。不启动模型或求解器 |
| powerzoo-core | `powerzoo/core` | 仅标准库。天气序列、CSV 质量处理、绕组和效率曲线、SOC 能量审计、同刻指标及反事实统计。禁止读取网页、注册算法或依赖 OpenDSS 活动指针 |
| powerzoo-backends | `powerzoo/backends/opendss` | 依赖平台、Core、Contracts。通过现有 ConfigLoader 和 grid_common.DSSSession 编译、采样、执行白名单动作、管理试验副本、装配冻结策略。获得其他后端后分别实现相同的会话契约 |
| powerzoo-studio | `studio` | 离线只依赖 Contracts 和 Python 标准库。在线通过公共 API 或安装入口装配。呈现、令牌、过期版本拒绝和本机参数文件由应用管理。兼容的天气及批量研究工具使用可选 Core |
| Assets | `assets` | 独立生成版本化资源和摘要，不导入 UI 或物理库。Studies 仅通过私有项目使用这些发布物 |

## 科研可视化边界

研究仓可选择输出 [通用可视化协议](../studio/VISUALIZATION.md)，也可保留已支持的原始轨迹。Contracts 校验接线、源字段与时钟，Studio 的适配层解释各实验的计量口径，图层与分析组件消费只读数据。底层求解仍由既有平台和物理后端负责。版本化 JSON 不要求把科研算法或实验原件装入 Studio。

现阶段按职责在现有包内组织。浏览器适配器和图层随 Studio 安装，Python 数据校验随 Contracts 安装。在线控制、设备建模和只读对照保持不同入口，共用可复用的渲染与时间组件。物理后端对 grid_common 的依赖留在原有边界内。

## 安装与扩展

从平台根目录执行。已经准备好环境时可用 `--no-deps` 分别构建。安装涉及多份 wheel 时应在一个命令安装到同一环境。五个包拥有不同文件，平台 wheel 不携带 Studio、Core、Contracts 或后端源码。独立环境安装时准备与仓库匹配的依赖和并列的 `configs`、`node_systems` 目录，作为受信任算例根目录。权重、场景数据与外部资产不随产品分发。

```powershell
python -m pip wheel --no-deps ./powerzoo/contracts ./powerzoo/core ./powerzoo/backends ./studio . -w results/wheels
python scripts/checks/check_distribution_packages.py
python -m pytest tests/test_distribution_components.py -q -o addopts=""
```

独立安装示例，路径由本地启动方提供。

```powershell
python -m pip install --find-links ./wheels powerzoo-studio powerzoo-backends
python -m studio --backend opendss --data-root ./case-bundle --workspace ./plans
```

只需要离线回放时安装匹配的 `powerzoo-contracts` 与 `powerzoo-studio`。只需要训练时保留原环境与平台。源代码内的 `studio/adapters` 只保留旧签名兼容入口，不进入 Studio wheel。原来的 `envs.distribution_sandbox` CLI 是显式进入客户端的兼容入口，需要安装 Studio。

```python
from contextlib import closing
from powerzoo.api import open_distribution

with closing(open_distribution("opendss")) as backend:
    with closing(backend.create(network="13Bus", mode="native")) as box:
        before = box.frame
        after = box.run("preview", key="Load.*", value=0.85)
        assert before["seconds"] == after["seconds"]
        committed = box.run("step")
        print(committed["indicators"])
```

新提供方在其 wheel 的 `[project.entry-points."powerzoo.distribution.v1"]` 下登记唯一名称和工厂。工厂接受本机显式配置 `data_root`、`happo`、`ppo`，返回 `DistributionBackend`。CLI 的 `--backend` 只选择已安装入口或平台的内置实现。拒绝重复名称和协议不兼容。注入的诊断和回放试验为可选能力，受信任路径只允许在命令行配置。

会话工厂按 `network / edition / wind / weather / plan / mode / climate / initial_version` 创建私有实例。`description()` 返回静态模型、指纹、设备与模式清单。`frame` 和 `run()` 共享版本、秒、收敛、实测和控制轨迹。`properties()` 只读，`climate_input()` 返回独立天气配置或带元数据的序列，`export_weather()` 给出可复现序列。第一次发布前核对版本与设备集合，模型重建使用上次版本作为起点。失败不能替换会话。实例和提供方都须关闭，先关闭会话。运行帧、录制 schema 1、天气 powerzoo.weather/1、诊断 powerzoo.diagnosis/1 分别演进。

## v1 兼容与外部分发演练

Studio 1.3、Contracts 1.1、Core 1.1、Backends 1.1 保留 v1 主协议。新客户端从可选的 `default_mode` 读取手动或原生首屏模式，旧提供方缺省原生。OpenDSS 可接收可选的 `controllers` 启动清单，按网络绑定权重。新增可选的 `step_s`、`environment`、`fork` 和 `study` 能力。只承诺两代共有的意图能互通，旧客户端不得修改新格式计划。研究台字段与实验口径见 [验收手册](../studio/LAB.md)。

```powershell
python scripts/checks/check_distribution_packages.py --compat-ref 4de9506b
python -m pip install ./powerzoo/contracts ./studio ./examples/radial_backend
python -m studio --backend radial --port 8922
```

第一行在临时目录构建并安装六个 wheel。可选提交号只接受本地可信的十六进制历史版本。新客户端与旧物理包、旧客户端与新物理包各自通过公共会话创建、三馈线原生运行、转手动和一次完整步进。独立示例只安装 Contracts、Studio 和 radial，不加载训练库、Core 或 OpenDSS。它求解三相平衡单段馈线的复功率与阻抗迭代，支持倍率、撤销和步进。与非平衡 OpenDSS 的对照范围限于接口与单位，不主张两种物理模型等价。后两行供独立虚拟环境安装。

## 接手与回滚

每个模块变更先给对应测试和失败用例。纯规则必须通过无 site-packages 导入。新增设备应覆盖属性注册、编译回读、同帧测量、权限和运行指纹、诊断及呈现。新增后端先证明同输入、同端口方向、相别及缺测规则，再对拍三条馈线。不降低训练绑定校验，不把示例规则当工程限制。

独立构建检查在全新临时目录排除 Studio，执行真实 24 步 HAPPO 更新、保存、配对评估和导出。另检验只安装播放器与协议时的回放，以及安装版在无 studio.adapters 的环境中经插件入口完成三馈线加载与步进。AST 检查防止平台反向依赖。短训只证明运行链路。另建独立径向算例后端并验证安装。尚未发布外部包或拆仓。

回滚时先移除策略参数或用 `--offline` 保留只读访问。模型覆盖可按组合恢复系统默认。程序集成如需撤回，应在任务分支使用独立回退提交，保留主线重构和用户工作区，禁止改写发布历史。
