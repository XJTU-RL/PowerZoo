# PowerZoo 平台开发指南与科研解耦规范

本文面向 PowerZoo 平台维护者与基于 PowerZoo 开展科研实验的开发者，定义**通用平台基线**与**科研案例研究**之间的工程边界、目录职责、分支治理、扩展接口与分级验收标准。

---

## 1. 核心设计原则：平台核与科研线彻底解耦

PowerZoo 平台与具体论文研究具有相反的生命周期：
* **平台线（`XJTU-RL/PowerZoo`）**追求接口稳定、配置驱动、跨平台可复现、持续清理冗余并高频合入 `main`。
* **科研线（具体论文/案例）**需要快速试错、冻结特定时间点的仿真协议、超参数与封存留出结果，且需要独立维护论文 LaTeX 与 Overleaf 同步。

因此必须遵守四条解耦原则：

1. **单向依赖**：科研代码依赖固定版本的 PowerZoo 平台；平台核心代码（`envs/`、`algorithms/`、`runners/`、`utils/`、`common/`、`scripts/`）**严禁反向导入** `research/` 或任何单篇论文专属逻辑（由 `tests/test_platform_decoupling.py` 强制守卫）。
2. **一科研线一独立仓库，一论文一独立 Overleaf 项目**：
   * 平台仓只维护通用底座；科研探索与投稿实验在独立科研仓库中通过固定版本（Git Tag 或 Commit SHA）依赖平台。新建科研仓可直接复制官方脚手架模板 [templates/research-study-template/](../templates/research-study-template/README.md)。
   * 每条科研主线的本地目录按 `code/` 与 `paper/` 分离；绑定 Overleaf 的论文仓库只保留纯 LaTeX 源码（`main.tex`、`references.bib`、图表等），**不得把平台或实验大代码库推入论文仓库根目录**，也不得让不同科研线共用同一个 Overleaf 项目。
3. **短命分支 + 标签冻结**：
   * 平台主仓仅保留 `main`、极少数在途任务分支及文档外链保护分支；PR 合并后应及时删除远端分支（建议开启仓库的 *Automatically delete head branches*）。
   * 历史阶段快照、封存实验基线与发布里程碑使用 **Git Tag**（如 `vX.Y.Z`、`archive/*`）冻结，不靠长期堆积远端分支保存历史。
4. **单向精选回流（Research → Platform）**：
   * 科研过程中沉淀的通用算例、标准适配器、稳定算法基线或诊断工具，经剥离论文硬编码、补齐配置契约与物理回归后，以独立干净 PR 回流至平台 `main`；一次性实验脚本与审稿补实验 hack 留在各自科研仓。

---

## 2. 平台分层架构与目录职责

| 架构层 | 仓库路径 | 职责与边界 |
| :--- | :--- | :--- |
| **物理仿真底座** | `envs/powergrid/`、`node_systems/` | OpenDSS 会话封装（`DSSSession`）、电路静态模型、依赖闭包与 SHA-256 校验；运行期不得改写受版本控制的原始 DSS 文件。 |
| **场景与配置层** | `scenarios/`、`configs/`、`utils/config_pipeline.py`、`utils/config_validation.py` | 叠加层（overlay）、数据契约、统一配置加载、覆盖优先级、未知字段拦截与最终配置快照。 |
| **任务环境与协议层** | `envs/<family>/`、`utils/environment_registry.py`、`envs/vvc/parallel_adapter.py` | VVC、SmartGrid、DSR、District Dispatch、Stackelberg、LFC 等任务环境及 Gymnasium / PettingZoo Parallel 适配器。 |
| **算法与训练入口** | `algorithms/`、`runners/`、`scripts/train.py`、`scripts/train_centralized.py`、`utils/train_cli.py` | 公共 MARL 入口与集中控制入口、能力预检（preflight）、策略更新、checkpoint 保存与重载回放。 |
| **验收与诊断层** | `scripts/check_*.py`、`scripts/benchmark_scale.py`、`tests/` | 运行时自检、物理一致性对照、性能剖析与自动化回归测试。 |

---

## 3. 工作区、分支与提交规范

详细日常命令参见 [分支与 worktree 开发](development.md)，平台侧强制执行以下规则：

1. **主目录只读，任务全走独立 worktree**：
   * 主工作区保留干净的 `main`，仅做只读检查或确认干净后的快进同步。
   * 每个独立平台任务新建独立分支 `sheldon123z/<topic>` 与独立目录 `.claude/worktrees/<分支名将 / 替换为 ->`。
   * 依赖/跨平台环境修复与 RL 奖励、动作、观测、算法流程改动必须**分开分支、分开提交、分开验收**。
2. **禁止在配置中写死本机路径**：
   * `configs/experiments/*.yaml` 与 `configs/envs_cfgs/*.yaml` 中一律使用相对仓库根的路径或配置引用（`system_ref`、`training_ref`），严禁写入 `C:\`、`D:\`、`/Users/`、`/home/` 等本机绝对路径。
3. **提交署名与 PR 规范**：
   * 提交前通过 `git var GIT_AUTHOR_IDENT` 与 `git var GIT_COMMITTER_IDENT` 核对身份；不附加工具或机器人署名。
   * 新建 PR 前先确认授权，不自动合并；PR 正文固定包含四章节：`变更摘要`、`Mock 与真实数据状态`、`验证记录`、`风险与回滚`。

---

## 4. 三大平台扩展点开发指南

为了让科研线“无需复制魔改平台源码即可开展创新”，平台侧新增能力必须优先落在这三个扩展点：

### 4.1 新增算例与工况（配置驱动）
1. 在 `node_systems/<case>/` 放置静态 DSS 入口与依赖，不运行时重写设备定义；在 `.gitattributes` 保持 `-text` 以确保跨平台精确字节与 SHA-256 一致。
2. 场景叠加层放入 `scenarios/<family>/<case>/`，在算例清单（如 `scenarios/vvc/cases.yaml`）中记录上游来源、摘要与能力边界（例如线间电压口径、是否具备线路热限）。
3. 在 `configs/envs_cfgs/` 与 `configs/experiments/` 组合最小实验配置，严禁将特定算例细节硬编码到 `scripts/train.py`。

### 4.2 新增任务环境或外部接口（Wrapper 优先）
1. 新任务优先组合 `envs/powergrid/session.py`（`DSSSession`）与 `DeviceControlEnv`，不强行继承某一特定任务的奖励设计。
2. 在 `utils/environment_registry.py` 登记配置 dataclass、包装器与交互类型（同步协作 vs 顺序非合作）。
3. 新增外部框架接口（如 PettingZoo Parallel、Gymnasium 单智能体封装）必须通过**同初态、同动作序列的物理一致性对照**，确认适配器不改变节点电压、设备出力与终止语义。

### 4.3 新增算法或集中控制后端（注册接入 + 能力预检）
1. 多智能体算法接入 `runners.RUNNER_REGISTRY` 并走 `scripts/train.py`；集中式单智能体算法走 `scripts/train_centralized.py`，不混淆两者口径。
2. 在能力预检中显式声明支持的动作空间（离散 / 连续 / 混合）、观测模式与多进程约束；对不支持的组合在启动仿真前显式报错拒绝。
3. 必须支持从磁盘独立进程加载固定权重执行策略回放（不更新参数、由原生仿真器重新计算物理量）。

---

## 5. 跨平台基线与分级验收标准

### 5.1 跨平台硬要求（Windows 原生 + Linux）
* **依赖与安装**：以 `requirements.txt` 为准，Windows 完整约束见 `constraints/windows-py310.txt`；切换 worktree 后执行 `python -m pip install --no-deps -e .` 与 `python -m pip check`。
* **无 POSIX 专有强依赖**：公共模块与脚本不得在顶层无条件 `import resource` / `fcntl` 等仅限 Unix 的模块；平台指标缺失时显式返回 `None`，不得伪造 `0`。
* **路径与编码**：统一使用 `pathlib.Path`；读写文本/JSON/YAML 文件显式指定 `encoding="utf-8"`；所有仿真与日志输出写入临时目录或结果目录，不污染版本库。
* **多进程兼容**：Windows 使用 `spawn` 启动子进程，环境参数与配置对象必须可 pickle，且带空格路径的临时目录必须正常通过 OpenDSS 编译。

### 5.2 四态分离验收矩阵

每次平台交付必须按以下四个层次分别报告，**禁止用前一层的通过冒充后一层**：

| 验收级别 | 验证内容 | 典型命令 / 证据 | 不可替代声明 |
| :--- | :--- | :--- | :--- |
| **L1 配置与静态契约** | 配置解析、预检拦截、依赖完整性、架构守卫 | `pip check`、`scripts/train.py --config ... --validate-config`、`pytest tests/test_platform_decoupling.py` | 仅证明配置合法，不证明物理求解正确 |
| **L2 原生与物理闭环** | OpenDSS 潮流收敛、双动作物理响应对照（设备出力、档位、SOC、相电压与功率平衡误差） | `scripts/check_runtime.py`、物理回归脚本、`tests/test_*_physics.py` | 仅证明动作真实作用于电网，不证明算法学好 |
| **L3 短训与恢复回放** | 真实梯度更新、多进程 `spawn`、CUDA、checkpoint 保存与独立重载回放 | `scripts/check_runtime.py --train --require-cuda`、`scripts/train.py` 冒烟配置、全量 `pytest` | 仅证明训练管线打通，不代表科研效果达标 |
| **L4 科研留出评估** | 固定协议、多随机种子、独立未见工况回放与统计判据 | 留在各自独立科研仓库按 `STUDY_PROTOCOL` 单独执行与封存 | 不由平台 CI 或冒烟训练替代 |

---

## 6. 科研成果回流平台准入清单

当某条科研线中的通用能力准备回流到 `XJTU-RL/PowerZoo` 时，须逐项满足：
- [ ] 已剥离论文专属路径、私密数据引用、临时画图脚本与硬编码超参；
- [ ] 已接入统一配置管线并通过 `--validate-config` 与能力预检；
- [ ] 附带不依赖外部私有数据的最小回归测试（含负例测试）及 L2 物理动作响应验证；
- [ ] 通过 `tests/test_platform_decoupling.py`、相关 `pytest` 套件及 `scripts/check_runtime.py --train`；
- [ ] 仅在对应范围变更时，于 `docs/development-roadmap.html` 对应泳道追加一条简短客观节点。
