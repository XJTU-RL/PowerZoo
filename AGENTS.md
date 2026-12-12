# PowerZoo 开发约定

- 使用中文沟通、提交和撰写 PR。
- 编写、重构和审查代码必须遵守 [软件设计与代码编写规范](docs/development.md#软件设计与代码编写规范)，提交前完成其中的自检。保持职责单一、参数直达、依赖可替换，优先简单组合，禁止重复业务规则和无实际用途的抽象。
- 主工作区的 `main` 只读。改动在 `sheldon123z/<topic>` 分支的独立 worktree 中完成，worktree 放在 `.claude/worktrees/` 下；同一任务复用已有 worktree。提交前运行 `python scripts/check_repo_conventions.py`，推送前用 `gh auth status` 确认账号是 `sheldon123z`。
- 不覆盖用户未提交的修改；不强推、不改写历史。清理前先预览，只清理自己的 worktree，禁止在主工作区 `git clean -ffdx`。
- 新建 PR 先询问用户，不自动合并。
- 验证范围随影响面扩大；如实区分通过、失败、未运行和跳过。模拟与真实数据、短训检查与研究结论分别报告，缺测不记为零，不改断言或基线来通过测试。
- 依赖或环境修复与 RL 奖励、动作、观测、参数流程的重构分开提交和验收。
- 开发方向、接入范围或验收状态变化时，在 `docs/development-roadmap.html` 对应泳道追加一个短节点。
