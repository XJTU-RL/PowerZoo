# PowerZoo 独立科研仓脚手架模板

本目录提供与 `XJTU-RL/PowerZoo` 平台主线**完全解耦**的标准科研仓库模板。新建一条论文或案例研究主线时，将本目录复制为独立 Git 仓库（建议私有仓 `powerzoo-study-<topic>`），按以下规范运作：

## 1. 目录结构

```text
<your-study-dir>/
├── code/                     # 复制本模板内容至此（独立研究代码仓）
│   ├── README.md
│   ├── STUDY_PROTOCOL.md     # 预注册实验协议、留出划分与四态验收表
│   ├── pyproject.toml        # 锁定 PowerZoo 平台版本（Tag 或 Commit SHA）
│   ├── configs/              # 本研究专属实验配置（相对路径，不写本机绝对路径）
│   └── src/study_example/    # 外层 Wrapper、自定义策略与标准账本导出脚本
└── paper/                    # 独立论文 / Overleaf Git 仓库（见 paper/OVERLEAF.md）
```

## 2. 消费 PowerZoo 平台的规范

1. **锁定平台版本**：在 `pyproject.toml` 中将 PowerZoo 依赖固定到具体 Git Tag 或 Commit SHA；实验进行期间不随 `main` 漂移。
2. **外层扩展，不改平台源码**：优先按“配置组合 → 外层 Wrapper（见 `src/study_example/wrapper.py`）→ 外部策略注册”的顺序实现创新，不拷贝整份 `envs/` 魔改。
3. **代码仓与 Overleaf 论文仓隔离**：`paper/` 绑定独立的 Overleaf 项目与纯 LaTeX 仓库，禁止把大代码库推入论文仓库根目录，禁止多篇论文共用同一个 Overleaf 项目。
4. **物理账本驱动论文图表**：所有实验结果必须先经独立进程留出回放导出结构化 JSON/CSV 账本（记录平台版本、研究代码 SHA、随机种子与数据摘要），再由绘图脚本生成图表送入 `paper/`。

## 3. 快速运行示例（L2 固定动作物理对照）

```bash
python src/study_example/run_study.py --output ./tmp_ledger/ledger.json
```

该脚本在不修改任何 PowerZoo 源码的前提下，通过外层 `StudyTelemetryWrapper` 加载 IEEE 13 原生 VVC 环境，运行 `all_low` 与 `all_high` 双臂对照并输出结构化物理账本 JSON。
