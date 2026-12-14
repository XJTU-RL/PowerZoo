# PowerZoo Research API v1 · 三馈线协同调频

`powerzoo.api.API_VERSION == 1`。当前环境标识为 `lfc/multifeeder-v1`，对应 60 Hz IEEE9 主网与 IEEE34、IEEE13、IEEE37 三条独立馈线，分别接入 Bus8、Bus6、Bus5。

| 位置 | 职责 |
| --- | --- |
| [scenarios/lfc/multifeeder/](../scenarios/lfc/multifeeder/) | `scenario.json` 提供默认时钟、设备动作和扰动，`wiring.json` 声明主网模型指纹、接线与基准功率 |
| [powerzoo/api/](../powerzoo/api/) | 稳定的导入入口，向独立研究仓提供环境、成对实验、回放与导出函数 |
| [联合仿真](../envs/lfc/multifeeder/)与[配网实现](../envs/lfc/feeders/) | 管理 MATLAB 和 OpenDSS 会话、工作副本、设备可行性、因果时钟与 PCC 计量 |
| [实验执行器](../common/paired_experiment.py)与[数据导出](../evaluation/lfc_artifacts.py) | 管理训练分支、检查点、恢复凭证、轨迹及其文件摘要 |
| 独立研究仓 | 决定策略观察什么、如何改派、用何种回报估计信用和更新参数，保留科学假设、强基线与留出协议 |

平台通过公开接口供研究仓调用。论文可用研究仓的 [paper 子模块](../templates/research-study-template/OVERLEAF.md) 单独版本化。运行实验不需要论文权限。第一阶段只交付数据回放案例，暂缓案例发布状态分级和 Studio 界面。

## 1. 准备与预检

原生仿真需要完整的 PowerZoo Git 工作区和可编辑安装。IEEE34 通过 `git archive HEAD` 提取已核验电路，其他入口还会读取平台脚本、场景和模型。请在已锁定版本的工作区根目录安装，运行研究程序时也要保证该根目录在 Python 导入路径中。不要同时加载多份平台源码。

```bash
python -m pip install -e .
python -m pip check
python -c "from powerzoo.api.lfc import verify_topology; print(verify_topology()['ports'])"
```

预检可离线核对 SLX 与三条接线。完整闭环另需匹配的 MATLAB Engine、Simulink、Simscape Electrical、显示会话以及以下外部输入，见[原生环境说明](../envs/lfc/README.md)。

- `STUDY_REFERENCE` 指向已登记的 IEEE34 静态工作点报告 `pair-packaged.json`。随意生成的同名报告将被拒绝。
- `STUDY_IEEE37` 指向 `ieee37.dss`，同目录应有 `IEEELineCodes.DSS` 与 `IEEE37_BusXY.csv`。三份文件均按原件核对 SHA-256。
- 学习策略另需研究协议指定的权重。调用 `verify_inputs(ieee37=..., reference=..., weights=..., expected=...)` 时，`expected` 为已登记的 `reference` 和 `weights` 摘要字典。只核对实际传入的可选项，未提供的输入仍待核验。

## 2. 运行一条原生轨迹

下例采用零支撑请求和空闲动作，检查固定控制下的物理链路。它不训练策略，也不检验算法收益。

```python
import os
from pathlib import Path

from powerzoo.api import make_env
from powerzoo.api.lfc import load_scenario, verify_inputs, verify_topology

cfg = load_scenario()
reference = Path(os.environ["STUDY_REFERENCE"])
ieee37 = Path(os.environ["STUDY_IEEE37"])
verify_topology()
verify_inputs(ieee37=ieee37)

with make_env(
    "lfc/multifeeder-v1",
    cfg=cfg,
    event=cfg["events"]["development"],
    reference=reference,
    ieee37=ieee37,
) as env:
    decision = env.reset()
    while decision is not None:
        request = dict.fromkeys(cfg["sites"], 0.0)
        actions = dict.fromkeys(cfg["sites"], 0)
        decision, frame, done = env.step(request, actions)
    frames, trace, sensors, reference_hz = env.result()
```

每次 `load_scenario()` 返回独立配置。默认从第 20 秒暂停处开始，执行 24 个一秒区间。每站的 `request` 是已生效的非负上调请求，单位 kW。`actions` 是进入 `cfg["actions_battery_pv_kw"]` 的整数索引，分别控制储能和光伏增量。两个字典都必须覆盖三站。最后一步返回 `(None, frame, True)`，完整结果可在关闭后读取。

### 两种接入方式

**逐步调用**时，`reset()` 和每个非末步的第一项返回 `Decision`，含区间编号、当前时刻、频率采样时刻、频率、频差、已到达的站点报告及其区间编号、慢层决策标记。最初两拍无已到报告。慢层每两秒决策一次，快层每秒执行。频率取决策之前的有效样点，PCC 报告在区间结束后 0.1 秒到达。第 22 拍使用第 20 拍的报告。调用方负责维护慢层指令的生效窗。

**接入调度器**时，可直接调用 `frames, trace, sensors, reference_hz = env.run(coordinator, emit)`。该方法自行重置环境并在结束或异常时释放资源。`emit` 接收单条事件字典，可省略。调度器实现下列方法。

| 方法 | 输入和输出 |
| --- | --- |
| `initialize(plants, emit)` | 初始化各站策略及本地状态。按站点读取 `topology(plant)` 和 `device_observations(plant)`，用 `plant.candidates()` 检查动作否决原因 |
| `dispatch(slot, now, freq_time, error, plants)` | 输入区间编号、决策时间、因果频率采样时间和频差（参考频率减实测频率，Hz）及各站对象。返回 `(request, actions)` |
| `receive(frame, plants)` | 接收已完成的快层区间，生成带到达时刻的报告。慢层只消费到达时刻早于本次决策的报告 |
| 可选 `meter_probe(slot, targets)` | 原生校准时原位修正主网支路的 P/Q 写入值。普通学习算法省略此方法 |

`frame` 包含已结算的动作、请求、实交、PCC 进线功率与主网目标。单拍实交按基态进口有功减当前进口有功计量。主网先使用已经到达的历史增量推进，设备执行后的新功率在之后的区间回传。不能将当前完整审计帧提前当作慢层观测。研究仓需要自行约束各智能体的信息范围。

`trace` 记录带原始时间戳的主网频率，单位秒和 Hz。`sensors[site]` 为各区间主网侧实测平均 P/Q，单位 kW 和 kvar。区分配网 PCC 读数、主网写入目标与主网传感器读数。接口不生成奖励，研究端从物理结果计算指标。

### 与归档脉冲逐拍对照

已有原始 `run1/pulse.jsonl` 时，设置 `PULSE_RECORD` 指向它，在平台根目录运行[固定动作对照](../scripts/lfc/check_multifeeder_api.py)。每次选择未使用过的输出目录。

```bash
python -m scripts.lfc.check_multifeeder_api --distribution-only \
    --reference "$STUDY_REFERENCE" --ieee37 "$STUDY_IEEE37" \
    --record "$PULSE_RECORD" --output results/pulse-distribution
```

`--distribution-only` 依次执行归档中的设备动作，核对 24 拍的三站时钟、PCC 有功无功与实交。具备 MATLAB 环境时，去掉该选项并换用新输出目录，增加对主网频率、目标、时序和独立传感器读数的比较。查看输出的 `report.json`，区分 `distribution_only` 和 `joint` 两种模式。脉冲对照只验证接口迁移与物理链路。

## 3. 成对训练、恢复与冻结评估

研究仓按 [PairedAlgorithm 协议](../common/paired_experiment.py) 实现可被 `spawn` 导入的模块级类。训练脚本在 `if __name__ == "__main__":` 下启动。每个执行器对应一个方法和种子。

- `frozen(model)` 返回应保持不变的各策略头摘要。
- `rollout(weights, case, branch, emit)` 接收序列化的 PyTorch 参数、工况、分支号和记录函数。每条分支自行创建新策略和独立物理会话，调用上节环境。返回字典包含 `frames`、`trace`、`sensors`、`ref`、`metrics`、`model_digest`、`frozen`。训练还提供 `focus`、`policies` 和算法更新所需的数据。
- `update(model, optimizer, left, right, emit)` 在主进程中根据通过核验的配对结果更新模型，返回可序列化的更新摘要。

训练的两条分支从同一策略权重和工况独立运行。按角色、站点和物理时刻对齐抽样，可使用 `powerzoo.api.experiment.keyed_uniform`。两侧 `policies` 按相同顺序记录 `role`、`site`、`slot`、`action`、`uniform`。只有焦点慢层决策可以独立抽样。`check_physical_pair` 检查扰动、时钟、非焦点抽数、截至焦点区间结束的物理前缀。焦点动作相同时，整条轨迹应保持一致。采用重跑方式，不要求仿真器支持状态快照。

下面的函数由研究端传入算法、初始模型、优化器、身份及工况。训练和留出工况都从索引 0 连续编号，各自须含 `split`、`index`、`episode_seed` 并满足研究协议。训练的 `split` 为 `train`。身份包含 `arm`、整数 `seed` 和初始权重文件的 `weights_sha256`。来源字段见下一节。

```python
import json
from powerzoo.api import Experiment


def train_and_evaluate(algorithm, model, optimizer, identity, provenance,
                       train_cases, heldout_cases, output):
    runner = Experiment(
        algorithm, model, optimizer=optimizer, output=output,
        identity=identity, provenance=provenance, workers=2,
    )
    run = runner.train(train_cases)
    last = run / f"{len(train_cases) - 1:04d}"
    receipt = json.loads((last / "receipt.json").read_bytes())
    digest = receipt["checkpoint_sha256"]
    runner.restore(last / "policy.pt", expected_sha256=digest,
                   identity=receipt["identity"])
    return runner.evaluate(heldout_cases, checkpoint_sha256=digest)
```

训练可用 `until=1` 先完成首个工况。续训时从相同初始权重和优化器重新构建执行器，在同一输出目录重放同一工况清单的调度。执行器逐项核对既有轨迹、父检查点链与更新摘要，恢复参数和优化器后继续。手动恢复时 `identity` 应取相应训练回执中的完整身份，需要恢复优化器时设置 `optimizer=True`。评估前显式加载对应权重，不能仅传入摘要。

执行结果位于 `output/<split>/<arm>/<seed>/<四位索引>/`。每对训练轨迹留存两份压缩日志、`update.json`、`policy.pt` 和 `receipt.json`。冻结评估生成单份压缩日志和 `replay/`。整组完成后才有 `complete.json`。详见[可执行的合成测试](../tests/test_api_experiment.py)，其中的测试梯度和虚拟量测只用于验证接口行为。

## 4. 离线回放、论文数据与案例

有评估输出时，可直接将任一工况的 `replay/` 传给下列函数。直接运行单条原生轨迹时，用 `save_episode` 建立同样的记录。每个输出路径必须是新目录。

```python
from powerzoo.api import export_case, export_paper, replay, save_episode


def archive(result, provenance, metrics, output):
    frames, trace, sensors, reference_hz = result
    recording = save_episode(
        output / "run", frames=frames, trace=trace, sensors=sensors,
        reference_hz=reference_hz, provenance=provenance, metrics=metrics,
    )
    export_paper(recording, output / "paper")
    case = export_case(recording, output / "case")
    return replay(case)
```

`provenance` 须提供 `source`（原生数据用 `native`，测试夹具用 `fixture`）、40 位小写 Git 提交 `platform_commit` 和 `study_commit`、非空 `inputs` 字典（每个输入对应 64 位小写 SHA-256）。关联论文时附上独立论文版本的 `paper_commit`。仿真输入和权重应以实际消费的文件为准。

- `export_paper` 输出 `frequency.csv`、`delivery.csv`、`metrics.csv` 及 `manifest.json`。未知恢复时间等缺测值可显式保留为 JSON `null`。论文图表由研究仓据此生成。
- `export_case` 只导出回放所需的白名单数据与来源摘要，包含 `episode.json` 和 `manifest.json`，不打包模型权重、私有工作目录或论文源码。两类导出均记录源轨迹摘要，原始完整记录留在本地。
- 安装了接口的环境可用 `replay(case)` 校验并读取案例。离线读取无需研究仓源码、原始实验目录、训练依赖或 MATLAB/OpenDSS。它只能展示已有数据，重新求解物理系统仍需原生环境和输入。

[回放与导出实现](../evaluation/lfc_artifacts.py) · [夹具测试](../tests/test_api_artifacts.py) · [时序测试](../tests/test_api_multifeeder.py)
