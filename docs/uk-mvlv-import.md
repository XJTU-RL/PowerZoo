# 英国 MV-LV 联合网络的导入与物理基线

算例 `uk_mvlv_hv_ug` 将中压馈线和 75 个低压子网作为一个耦合电路求解。这里记录文件身份、口径和固定动作结果。大规模计时对照见[局部观测与性能](scale-local-obs.md)。

## 数据来源与许可

- 上游为 [uk-mvlv-models](https://github.com/deakinmt/uk-mvlv-models)，登记版本
  `e97e260ed46b2ad818f1a701ba2b95f269c9c12c`。
  接入对象为 `HV_UG_full.zip`（9,257,503 字节，
  SHA-256 `23ab52a9bc3d678ae2e9e3d0c0376a005aacd4471bb3498d8318a4cf64074808`）。
- 出处论文：M. Deakin, D. Greenwood, S. Walker, P. C. Taylor, "Hybrid European
  MV-LV Network Models for Smart Distribution Network Modelling", 2021 IEEE
  Madrid PowerTech（arXiv:2009.14240）。
- 登记时未确认再分发许可，UKGDS 和 ENW LVNS 原始素材另有条款。仓库仅保存[来源登记](../utils/external_cases.py)、配置与工具，压缩包和展开的模型留在本地。

获取与校验（默认落到仓库 `data/external/`，可用 `POWERZOO_EXTERNAL_CASES`
或 `--data-dir` 改到仓库外）：

```bash
python scripts/cases/download_external_case.py --case uk_mvlv_hv_ug          # 下载+校验+解压+写 manifest
python scripts/cases/download_external_case.py --case uk_mvlv_hv_ug --verify # 复核
```

下载脚本逐成员检查压缩包路径（拒绝绝对路径与 `..`），校验 SHA-256 与字节数，
任何不符即删除产物报错；来源（URL、上游提交、SHA-256、下载时间、引用、许可
说明）写入 `data/external/uk_mvlv_hv_ug/manifest.json`，与代码内登记值双向核对。

## 联合网络入口

模型组织：`master_mvlv.dss` 为唯一入口，redirect 引用 `transformers/regcontrols/
lines/loads.dss`（MV 网）与 `redirect_lv_ntwx.dss`（75 个 LV **slave** 子网，
经文本 redirect 挂入同一电路；各子网目录里的 `master_network_*.dss` 是可独立
运行版，**不得**遍历执行）。`lds_edit.dss` 把 75 个 11kV 中压集中负荷全部
`enabled=False`——需求改由 LV 明细网承载，**重新启用会重复计负荷**，禁止。
`generators.dss`（22 台 DG，全部 `enabled=False`）未被主入口引用，不进电路。
主入口末尾自带 `solve` 与 `energymeter`；`set voltagebases="33.0,11.0,0.3984"`。

- **零修改声明**：此处对上游模型文件不做任何修改（无 overlay、无设备重写）。
  适配层 = 来源登记 + 系统 YAML + 清单/对照工具。DSSSession 把模型目录整体复制
  到临时目录后在副本上编译，源目录只读（沿用 9500/8500 的既有机制）。
- 反斜杠 redirect（`lvNetworks\...`）在本仓 DSS C-API 0.14.5 引擎（macOS 实测）
  可直接编译，无需改路径；该结论随 A/B 对照逐点一致共同验证。
- 联合网络经主入口引用 LV 子网：引擎实测 75 个 slave 网全部进同一电路
  （Generator 计数 0 印证 generators.dss 未被引用）。

## 结构清单

运行 `python scripts/cases/inspect_external_case.py --case uk_mvlv_hv_ug`，报告写入
`results/validation/external/uk_mvlv_hv_ug_inventory.json`。要点：

| 项 | 值 |
| --- | --- |
| 电路/频率 | `hv_ug_mvlv`，50 Hz |
| 电压基值 | 33 / 11 / 0.3984 kV（LV 基值=230V×√3） |
| 母线数（NumBuses） | **37,629**（全部为三相节点齐备母线） |
| 电气节点（NumNodes） | **112,887**（即相节点数） |
| 负荷 | 19,072 个：18,997 启用（19,031 kW / 6,255 kvar）+ 75 禁用（铭牌 24,274 kW）；18,980 单相 230V + 92 三相 |
| 线路 | 37,552 条，全部启用、无开断 |
| 变压器 | 77 台（2×33/11kV 26.4MVA 主变 + 75 个 LV 站的 11/0.416kV 配变） |
| 调压器 | 2 个原生 RegControl（vreg=104、band=1.3、ptratio≈63.51、NumTaps=19、tap 范围 0.9708–1.1764，MaxTapChange=16），绑定 2 台主变第 2 绕组 |
| 电容/PV/储能/电容控制 | **全部为 0**（模型无此类设备） |
| 依赖闭包 | 从入口经 redirect 展开 1,159 个唯一脚本文件（.dss/.txt），逐文件 SHA-256；缺失依赖报 `文件:行号` |
| 源 | Vsource 33kV，pu=1.02，经近零阻抗 sourceZ 线到 301 母线 |

「设备存在」与「由智能体控制」是两个口径：清单只报告设备存在与原生控制器
绑定；智能体控制范围由 `configs/systems/UKMVLV_HVUG.yaml` 的 `devices:` 段
声明（调压器 `action_num: 20`——NumTaps=19 为素数，动作间隔必须
整除 19，故 20 档；无电容/储能/PV 可控项）。

## 原生基线与 A/B 对照

```bash
python scripts/cases/check_uk_mvlv.py
python -m pytest tests/test_external_cases.py -o addopts="" -q
```

缺少外部文件时，对应的物理测试会跳过。

- **A1**：DSS 引擎按模型原文编译（入口自带 solve；求解器为引擎默认
  15 次迭代 / 1e-4 容差，静态控制模式）。
- **A2**：同引擎编译后显式对齐 DSSSession 求解设置（snapshot、controlmode=
  static、maxiterations=100、tolerance=1e-8）再求解——与 B 严格同口径。
- **B**：`envs.grid_common.session.DSSSession` 加载同一模型（临时副本 + 全文件 SHA-256
  身份 `model_sha256`），`solve(native_controls=True)` **保留原生 RegControl**
  参与求解（会话默认路径关闭控制、由智能体直接改分接，本基线不用）。

结果（同引擎 dss-python 0.15.7 / C-API 0.14.5，同源电压 pu=1.02，同负荷）：

| 对照 | 逐节点电压 max\|Δ\| | 源端 P/Q 相对差 | 损耗相对差 | 元件数/档位/开断 |
| --- | --- | --- | --- | --- |
| **A2 vs B** | **0.0（112,887 节点逐点全等）** | **0.0** | **0.0** | 全等，match=通过 |
| A1 vs A2 | 7.2e-6 pu（均值 6.7e-7） | 6.2e-6 | 1.4e-5 | 全等 |

- 公差依据：同引擎同模型两处编译的数值路径一致，A2/B 应达浮点噪声量级
  （电压 ≤2e-6 pu、功率 ≤1e-6），实测为**精确零差**；超出即判失败退出非零。
- A1→A2 的差异即「引擎默认 vs 会话设置」的求解器灵敏度（1e-4→1e-8 容差），
  单独量化报告，不与 A/B 对照混同。
- 原始快照收敛（Newton 14 次迭代 / 3 次控制迭代）但**存在原始越限，按原样
  保留报告**：max 1.0825 pu、min 0.9657 pu、55,253/112,887（49%）节点高于
  1.05 pu（源 1.02 pu + vreg 104 的整定结果）。此处不设校准工况、不改源模型。
- 功率口径：源端注入 19,957.3 kW / 9,042.5 kvar（TotalPower 取负=送出）；
  损耗 760.57 kW / 2,732.8 kvar（引擎 `Losses` 单位为 W，除以 1000 记 kW；
  逐支路求和与 `Circuit.Losses` 双口径**完全一致**）。

## 用户控制与测量边界

- 上述对照启用原生 RegControl。VVC 策略接管分接时，关闭相应原生控制，需单独核验电压响应。该模型仅有两台可控调压器，静态快照不提供负荷时序。
- 禁用负荷不参与注入。引擎无法返回这些元件的 `NodeOrder` 时，会话按端子显式相别或默认相序推导，并补齐中性导体。该方法曾在 UK、8500、9500 的 70,842 个启用元件上与原生读数比对一致。
- 采用 `observation_neighborhood=2` 的历史 VVC 单步检查得到 46 维观测和两个调压器智能体。固定动作证明配置、求解和投影可用，尚未据此验证训练收益。
