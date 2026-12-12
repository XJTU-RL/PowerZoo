# 参与开发

日常约定只有一份事实源：根目录的 [AGENTS.md](../AGENTS.md)。分支命名、主工作区状态、提交署名和
PR 正文章节由 `python scripts/check_repo_conventions.py` 核对，CI 在每个 PR 上运行同一检查。

## 新建任务

从已验证的 `main` 创建分支和独立 worktree（PowerShell 示例，任务名称应描述实际工作）：

```powershell
git worktree add -b sheldon123z/config-pipeline .claude/worktrees/sheldon123z-config-pipeline main
Set-Location .claude/worktrees/sheldon123z-config-pipeline
python -m pip install --no-deps -e .
python scripts/check_repo_conventions.py
```

`pip install -e .` 会把当前 Python 环境的包路径指向这个 worktree。共用环境时，切换任务后需重新执行该命令；
同时开发不同依赖组合时，为各 worktree 创建独立环境。Windows 修复尚未合入时，从明确依赖的任务分支创建。

## 提交与推送

提交身份只在仓库本地或单次命令设置，不修改全局 Git 配置，不重写已有提交的署名。推送账号与提交署名是两件事：
用 `gh auth status` 核对实际凭据账号，`user.name` 不能改变推送账号；连接器登录成功不代表本机凭据可用。
凭据不可用时停止推送并报告，不输出 token。

## 合并前验证

```powershell
python -m pip check
python scripts/check_runtime.py --train
python -m pytest tests/ -o addopts="" -q
git diff --check
```

CUDA 环境另运行 `python scripts/check_runtime.py --train --require-cuda`。纯文档改动检查内容、链接与差异即可。
