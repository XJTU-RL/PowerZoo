# 关联一篇独立论文

研究仓只记录论文仓库的地址和确定的提交。论文作者在论文仓维护 LaTeX、插图、表格和参考文献。运行实验、安装依赖和执行研究测试无需论文访问权限。

## 首次接入

在新建的独立研究仓中操作。不要在 PowerZoo 平台仓或模板原目录执行。选择单篇论文的 GitHub 仓库，确认目标分支与投稿稿件相符。仓库地址不得含令牌。若论文仓私有，先确认研究仓的读者可以看到它的名称与地址。

```bash
git submodule add -b main "$PAPER_REPO_URL" paper
git submodule status -- paper
git diff --cached --submodule=log -- .gitmodules paper
```

确认后将 `.gitmodules` 和 `paper` 指针一起提交。其他作者从普通克隆运行 `git submodule update --init -- paper` 即可取得该版本。已有本地稿件时，先核对工作区状态，避免覆盖未提交的修改。

## 改稿与复现

1. 先检查 `git -C paper status -sb`。子模块通常处于分离 HEAD，改稿前在论文仓新建或切换到自己的任务分支。
2. 论文图表应能追溯到研究代码提交、平台版本和数据摘要。原始轨迹、权重和训练代码保留在实验侧。
3. 在论文仓独立提交，确认其他作者可以从该仓取回目标版本。核对 `paper/` 当前指向的提交后，在研究仓执行 `git add -- paper` 和 `git diff --cached --submodule=log -- paper`。单独提交研究仓的指针更新。
4. 一篇论文对应一个 Overleaf 项目。子模块不负责双向同步，不应将 Overleaf 私有地址或凭据写入研究仓。公开案例仅导出许可范围内的成果，不打包私有论文或 Git 元数据。
