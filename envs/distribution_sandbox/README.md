# `envs/distribution_sandbox` — 交互式配电网沙盘

基于真实 `envs/grid_common/session.py`（`DSSSession`）构建的轻量级配电网可视化交互沙盘，支持 13Bus / 34Bus 实时潮流推演、风光天气调节、分类负荷交互以及 VVC 策略/基线录制回放。

## 快速启动

```bash
python -m envs.distribution_sandbox
```

浏览器端到端验收脚本见 `scripts/checks/check_distribution_sandbox_browser.py`，设计说明见 `docs/plans/2026-12-13-distribution-sandbox.md`。
