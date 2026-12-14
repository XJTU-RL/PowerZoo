# PowerZoo 独立科研仓脚手架模板

**一个共享平台、一个研究仓库、一条核心算法主线、一个明确的科学问题、一篇目标论文、一个可复现的科研案例。**

将本模板复制到独立研究仓，使用锁定版本的 PowerZoo。论文以可选的 Git 子模块关联。先确定研究问题、强基线、物理约束、评价指标和停止条件，再按协议开展实验。

## 1. 目录结构

```text
<研究仓根目录>/
├── README.md
├── STUDY_PROTOCOL.md     # 预注册实验协议、留出划分与验收表
├── pyproject.toml        # 锁定平台版本
├── configs/              # 研究专属实验配置
├── src/study_example/    # 环境扩展、策略及账本导出
├── OVERLEAF.md           # 论文仓的接入及版本更新流程
└── paper/                # 初始化子模块后出现
```

## 2. 消费 PowerZoo 平台的规范

1. **锁定平台版本**。在 `pyproject.toml` 中固定平台标签或完整提交哈希，实验期间不跟随 `main` 漂移。
2. **使用平台扩展接口**。先尝试配置组合，再按需编写[环境包装器](src/study_example/wrapper.py)或注册外部策略。
3. **论文独立维护**。按[论文仓接入说明](OVERLEAF.md)挂载 `paper/`。研究环境不读取论文源码。
4. **保留图表来源**。从独立进程的留出回放导出 JSON/CSV 账本，记录平台版本、研究代码提交、随机种子与数据摘要，再将生成的图表交付到论文仓。

## 3. 快速运行示例（L2 固定动作物理对照）

```bash
python src/study_example/run_study.py --output ./tmp_ledger/ledger.json
```

该脚本在不修改任何 PowerZoo 源码的前提下，通过外层 `StudyTelemetryWrapper` 加载 IEEE 13 原生 VVC 环境，运行 `all_low` 与 `all_high` 双臂对照并输出结构化物理账本 JSON。
