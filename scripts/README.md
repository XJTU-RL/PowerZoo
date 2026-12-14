# PowerZoo `scripts/` 入口分层说明

为避免将公共训练入口与专项工程诊断脚本混淆，本目录按职责分为四层。日常平台开发与新算例验证请优先从第 1、2 层进入。

## 1. 公共训练与核心入口（首选）

| 脚本 | 用途 | 典型示例 |
| :--- | :--- | :--- |
| `train.py` | 公共 MARL 训练入口（覆盖六类电力环境，带能力预检与配置校验） | `python scripts/train.py --config configs/experiments/vvc_13bus_smoke.yaml --validate-config` |
| `train_centralized.py` | 集中式单智能体训练与重载入口（SB3 PPO/SAC/TD3、LDCPPO、CBESS） | `python scripts/train_centralized.py --config configs/experiments/cbess_ldcppo_quickstart.yaml` |
| `eval.py` | 统一独立进程策略/基线回放与标准物理账本 CLI（导出 JSON/CSV，VVC 单回合检查点配对 hold 可加 `--sandbox` 导出沙盘回放） | `python scripts/eval.py --config configs/experiments/vvc_13bus_smoke.yaml --baseline hold --output <dir>` |
| `vvc_case_library.py` | VVC 算例清单查询、上游原件核验与参考场景目录生成（IEEE 34/123） | `python scripts/vvc_case_library.py list` |

## 2. 跨平台运行时与环境家族验收

| 脚本 | 用途 |
| :--- | :--- |
| `check_studio_svg_e2e.py` | 在临时 13Bus 模型中用 Chrome 核验 SVG 的新增、双向无功、限幅、实测与模型复位 |
| `check_distribution_sandbox_browser.py` | 启动 `python -m envs.distribution_sandbox` 后，用 Playwright 与 Chrome 核验 13Bus、34Bus、天气、分类负荷、母线告警、反事实诊断与逐对象点选，`--output` 可保存截图 |
| `check_runtime.py` | 跨平台最小基线自检（OpenDSS 双引擎、CUDA、带空格路径、spawn 多进程、可选 `--train --require-cuda`） |
| `check_training.py` | 五类电力环境公共 CLI 短训练与恢复冒烟 |
| `check_capabilities.py` | 环境与算法能力矩阵及预检拦截核验 |
| `check_vvc.py` / `check_vvc_acceptance.py` / `check_vvc_case_library.py` | VVC 物理、五阶段验收契约与算例库验证 |
| `check_smartgrid.py` / `generate_smartgrid_data.py` | SmartGrid 数据契约、原生与短训练验收 |
| `check_dsr.py` / `check_district.py` / `check_pricing.py` | 故障恢复（DSR）、区域调度、顺序定价物理验收 |
| `check_lfc.py` | LFC 环境配置校验及可选 MATLAB 联合仿真检查（`--matlab`） |
| `replay_ieee34_vvc.py` | 生成或核对固定动作的 IEEE34 原生 VVC 参考轨迹（`run` / `check`，见 `docs/case-studies/vvc-ieee34/native-reference.md`） |

## 3. 外部算例接入与规模性能基准

| 脚本 | 用途 |
| :--- | :--- |
| `download_external_case.py` / `inspect_external_case.py` | 下载与盘点可选外部公开算例（SMART-DS、UK MV-LV 等） |
| `check_smartds.py` / `check_uk_mvlv.py` | SMART-DS 与 UK MV-LV 外部算例物理基线对照 |
| `benchmark_scale.py` | 大规模算例（34Bus_PV / 9500Node / UKMVLV / SMARTDS）互斥分段耗时与峰值内存基准 |
| `benchmark_vvc.py` | IEEE 34/123 合成验证日同工况对照。用 `python scripts/benchmark_vvc.py --output results/vvc-validation` 创建独占报告，协议见[蓝图](../docs/platform-blueprint.md) |
| `export_showcase.py` | 展示资源导出脚本 |

## 4. LFC 工程平台核验链（IEEE 34 / 123 专项）

以下脚本属于主线已合入的 IEEE 34/123 双向调频工程平台核验链（由 `docs/lfc-engineering-platform.md`、`docs/lfc-123-transfer-calibration.md` 与 `tests/test_lfc_*.py` 引用），**不等同于**独立科研仓中的三馈线反事实 MARL 论文实验：

* `check_lfc34_*`（`bus8_loop` / `coupling_inputs` / `flexible_load` / `operating_point` / `tap_hold`）
* `check_lfc123_storage_absorption.py`、`check_lfc_123_*`（`availability_dynamic` / `coupling` / `feedback_engineering` / `transfer`）
* `check_lfc_bus8_return_order.py`、`check_lfc_platform_witness.py`、`verify_lfc_platform_evidence.py`
* `lfc_bus8_exchange.py`、`lfc_bus8_receiver.py`、`plot_lfc_bus8_calibration.py`、`score_lfc123_storage_absorption.py`、`summarize_lfc_bus8_calibration.py`

## 5. 仓库约定核对

| 脚本 | 用途 |
| :--- | :--- |
| `check_repo_conventions.py` | 核对分支命名、worktree 位置、提交署名与 PR 正文章节；子命令 `all`（默认）、`branch`、`worktree`、`commits --base <ref>`、`pr-body --pr-body <文件或 ->`，由 CI 的 Repo conventions 作业调用 |
