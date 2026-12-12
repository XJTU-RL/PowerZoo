# 独立论文 / Overleaf 挂载规范

本目录仅用于存放**本科研主线专属**的论文源码（或作为挂载独立 Overleaf Git 仓库的占位说明）。

## 强制隔离规则

1. **一论文一 Overleaf 项目**：不同科研主线必须使用各自独立的 Overleaf 项目与独立 Git 论文仓库，严禁混用。
2. **代码与论文分离**：不要把 `../src/`、`../configs/`、原始仿真轨迹或 PowerZoo 平台代码提交到绑定 Overleaf 的论文仓库根目录，防止破坏 Overleaf 编译与 GitHub Sync。
3. **可追溯图表交付**：所有放入论文 `figures/` 或 `tables/` 的图表，必须在对应的提交说明或元数据文件中记录生成该图表的代码仓 Commit SHA、PowerZoo 版本 Tag 与数据摘要。
