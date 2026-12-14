# PowerZoo 平台开发指南与科研解耦规范

本文面向 PowerZoo 平台维护者与基于 PowerZoo 开展科研实验的开发者，定义**通用平台基线**与**科研案例研究**之间的工程边界、目录职责、扩展接口与分级验收标准。分支、署名与 PR 约定只有一份事实源：[AGENTS.md](../AGENTS.md)，由 `scripts/check_repo_conventions.py` 和 CI 核对。

---

## 1. 核心设计原则：平台核与科研线彻底解耦

平台维护通用科研能力，研究仓负责算法创新与科学验证，论文子仓负责理论表达和成果呈现。成果经核验后回归 PowerZoo 案例库，须能追溯到论文、算法版本和原始实验证据。接口变更不得改变科学问题、评价口径和已有验证结论；如出现差异，先定位原因，再决定是否迁移。

平台线（`XJTU-RL/PowerZoo`）追求接口稳定、配置驱动、跨平台可复现；科研线需要快速试错、冻结特定时间点的仿真协议，并独立维护论文。


1. **单向依赖**：科研代码依赖固定版本（Git Tag 或 Commit SHA）的平台；平台核心包（`envs/`、`algorithms/`、`runners/`、`utils/`、`common/`、`scripts/`）不得导入 `research/`，由 `tests/test_platform_decoupling.py` 守卫。
2. **一个共享平台、一个研究仓库、一条核心算法主线、一个明确的科学问题、一篇目标论文、一个可复现的科研案例。** 复制[研究模板](../templates/research-study-template/README.md)后，在独立研究仓中通过 [paper 子模块](../templates/research-study-template/OVERLEAF.md)锁定稿件版本。论文和 Overleaf 单独维护，平台、实验和公开案例都不依赖论文权限。
3. **短命分支 + 标签冻结**：PR 合并后及时删除远端分支；历史快照、封存实验基线与发布里程碑用 Git Tag（如 `vX.Y.Z`、`archive/*`）冻结。
4. **单向精选回流（Research → Platform）**：科研过程中沉淀的通用算例、标准适配器、稳定算法基线或诊断工具，剥离论文硬编码、补齐配置契约与物理回归后，以独立 PR 回流平台；一次性实验脚本与审稿补实验的临时改动留在各自科研仓。

---

## 2. 平台分层架构与目录职责

| 架构层 | 仓库路径 | 职责与边界 |
| :--- | :--- | :--- |
| **物理仿真底座** | `envs/grid_common/`、`node_systems/` | OpenDSS 会话封装（`DSSSession`）、电路静态模型、依赖闭包与 SHA-256 校验；运行期不得改写受版本控制的原始 DSS 文件。 |
| **场景与配置层** | `scenarios/`、`configs/`、`utils/config_pipeline.py`、`utils/config_validation.py` | 叠加层（overlay）、数据契约、统一配置加载、覆盖优先级、未知字段拦截与最终配置快照。 |
| **任务环境与协议层** | `envs/<family>/`、`utils/environment_registry.py`、`envs/vvc/parallel_adapter.py` | VVC、DerVVC、DSR、District Dispatch、LFC 等任务环境及 Gymnasium / PettingZoo Parallel 适配器。 |
| **算法与训练入口** | `algorithms/`、`runners/`、`scripts/train.py`、`scripts/train_centralized.py`、`utils/train_cli.py` | 公共 MARL 入口与集中控制入口、能力预检（preflight）、策略更新、checkpoint 保存与重载回放。 |
| **验收与诊断层** | [脚本索引](../scripts/README.md)、`scripts/checks/`、`scripts/cases/`、`scripts/benchmarks/`、`scripts/lfc/`、`tests/` | 运行时自检、物理一致性对照、性能剖析与自动化回归测试。 |

---

## 3. 平台扩展点开发指南

平台侧新增能力优先落在三个扩展点，科研线无需复制改写平台源码。

### 命名与现有入口

`PowerZoo` 是分发包名。科研接口建议使用 `powerzoo.api` 作为公共命名空间，具体论文使用自己的包名（例如 `lfc_study`）。[Research API v1](research-api.md) 已提供三馈线接入、配对实验、独立回放和导出。`scenarios/` 只放场景数据，`powerzoo.api` 只提供公开调用接口，物理实现位于 `envs/lfc/`，实验与导出实现位于 `common/`、`evaluation/`。现有研究可用[环境包装器示例](../templates/research-study-template/src/study_example/wrapper.py)和训练入口的 `--plugin 模块名:注册函数` 接入。专项核验命令见[脚本索引](../scripts/README.md)，避免将其私有函数作为新的长期依赖。

### 3.1 新增算例与工况（配置驱动）
1. 在 `node_systems/<case>/` 放置静态 DSS 入口与依赖，不在运行时重写设备定义；`.gitattributes` 对 `node_systems/**` 与 `scenarios/**` 保持 `-text`，保证跨平台精确字节与 SHA-256 一致。
2. 场景叠加层放入 `scenarios/<family>/<case>/`，在算例清单（如 `scenarios/vvc/cases.yaml`）中记录上游来源、摘要与能力边界（例如线间电压口径、是否具备线路热限）。
3. 在 `configs/envs_cfgs/` 与 `configs/experiments/` 组合最小实验配置，不把特定算例的细节写进 `scripts/train.py`。

### 3.2 新增任务环境或外部接口（Wrapper 优先）
1. 新任务优先组合 `envs/grid_common/session.py`（`DSSSession`）与 `DeviceControlEnv`，不强行继承某一特定任务的奖励设计。
2. 在 `utils/environment_registry.py` 登记配置 dataclass、包装器与交互类型（同步协作 vs 顺序非合作）。
3. 新增外部框架接口（如 PettingZoo Parallel、Gymnasium 单智能体封装）必须通过**同初态、同动作序列的物理一致性对照**，确认适配器不改变节点电压、设备出力与终止语义。

### 3.3 新增算法或集中控制后端（注册接入 + 能力预检）
1. 多智能体算法接入 `runners.RUNNER_REGISTRY` 并走 `scripts/train.py`；集中式单智能体算法走 `scripts/train_centralized.py`，两者口径不混用。
2. 在能力预检中显式声明支持的动作空间（离散 / 连续 / 混合）、观测模式与多进程约束；不支持的组合在启动仿真前显式报错。
3. 必须支持从磁盘以独立进程加载固定权重执行策略回放（不更新参数，由原生仿真器重新计算物理量）。

---

## 4. 跨平台基线与分级验收标准

### 4.1 跨平台硬要求（Windows 原生 + Linux）

- **依赖与安装**：以 `requirements.txt` 为准，Windows 完整约束见 `constraints/windows-py310.txt`；切换 worktree 后执行 `python -m pip install --no-deps -e .` 与 `python -m pip check`。
- **静态守卫**（`tests/test_platform_hard_requirements.py`）：公共模块与脚本不在顶层无条件导入 `resource`、`fcntl`、`msvcrt` 等平台专用模块；文本读写显式指定 `encoding`；缩进不引入制表符；CI 覆盖最低支持的 Python 版本。
- **运行期要求**：平台指标缺失时显式返回 `None`，不伪造 `0`；Windows 使用 `spawn` 启动子进程，配置对象可 pickle，带空格路径的临时目录须通过 OpenDSS 编译（`tests/test_windows_runtime.py`）。仿真与日志输出写入临时目录或结果目录；CI 在运行检查后核对受版本控制的算例与研究数据未被改写。

### 4.2 四态分离验收矩阵

每次平台交付按以下四个层次分别报告，**不得用前一层的通过冒充后一层**：

| 验收级别 | 验证内容 | 典型命令 / 证据 | 不可替代声明 |
| :--- | :--- | :--- | :--- |
| **L1 配置与静态契约** | 配置解析、预检拦截、依赖完整性、架构守卫 | `pip check`、`scripts/train.py --config ... --validate-config`、`pytest tests/test_platform_decoupling.py` | 仅证明配置合法，不证明物理求解正确 |
| **L2 原生与物理闭环** | OpenDSS 潮流收敛、双动作物理响应对照（设备出力、档位、SOC、相电压与功率平衡误差） | `scripts/check_runtime.py`、物理回归脚本、`tests/test_*_physics.py` | 仅证明动作真实作用于电网，不证明算法学好 |
| **L3 短训与恢复回放** | 真实梯度更新、多进程 `spawn`、CUDA、checkpoint 保存与独立重载回放 | `scripts/check_runtime.py --train --require-cuda`、`scripts/train.py` 冒烟配置、全量 `pytest` | 仅证明训练管线打通，不代表科研效果达标 |
| **L4 科研留出评估** | 固定协议、多随机种子、独立未见工况回放与统计判据 | 留在各自独立科研仓库按 `STUDY_PROTOCOL` 单独执行与封存 | 不由平台 CI 或冒烟训练替代 |

---

## 5. 科研成果回流平台准入清单

通用能力回流 `XJTU-RL/PowerZoo` 前，须逐项满足：

- [ ] 已剥离论文专属路径、私密数据引用、临时画图脚本与硬编码超参；
- [ ] 已接入统一配置管线并通过 `--validate-config` 与能力预检；
- [ ] 附带不依赖外部私有数据的最小回归测试（含负例测试）及 L2 物理动作响应验证；
- [ ] 通过 `tests/test_platform_decoupling.py`、相关 `pytest` 套件及 `scripts/check_runtime.py --train`；
- [ ] 仅在对应范围变更时，于 `docs/development-roadmap.html` 对应泳道追加一条简短客观节点。


### 当前范围和后续案例库

第一阶段交付数据回放案例与论文表格，沿用现有证据和输入完整性检查。暂缓案例状态分级、自动发布和 Studio 界面。导出的回放不能证明论文已发表、可重新训练或已独立复验。

Studio 建设时可在“科研案例库 → 负荷频率控制 → 多配网协同调频”下展示论文、数学模型、算法结构、系统拓扑、实验配置、结果和交互回放。仅在具备原生环境、权重和授权输入后才提供复现实验入口。Studio 读取平台接口和可公开的数据包，不读取私有论文仓。
