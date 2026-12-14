# IEEE34 VVC 固定动作原生参考

这份参考用 PowerZoo 的现有 VVC MARL 入口重放 24 个固定的一小时区间，供检查第三方接口的设备映射、物理读回和终止语义。动作来自手写表，覆盖投切、变档、空闲、充放电和 SOC 限幅。全部结果属于一个合成验证日。

## 复跑与核对

在仓库根目录使用项目的 [Python 依赖](../../../requirements.txt)。输出根目录可以位于仓库外，每次给 `run` 一个尚未创建的子目录。

```sh
out="$(mktemp -d)"
python -m scripts.cases.replay_ieee34_vvc run "$out/native"
python -m scripts.cases.replay_ieee34_vvc check "$out/native/trace.json"
```

[回放脚本](../../../scripts/cases/replay_ieee34_vvc.py)用 [#70 算例登记](../../../scenarios/vvc/cases.yaml)的 `stage_reference("ieee34", ...)` 生成底板、独立储能叠加层和既有 [vvc_reference_smoke 预设](../../../configs/experiments/vvc_reference_smoke.yaml)，再经 `ConfigLoader` 和 `make_power_env("vvc", ..., rank=0, seed=17)` 走正式构造、`reset`、`step` 和关闭路径。生成的 `replay.yaml` 含该次运行的模型与数据绝对路径，可供同一目录上的对照接口直接使用。换机器时需要重新生成目录。

- **数据。** 公共合成器，种子 `118603`、噪声 `0.0`、每个划分 8 日。读取 `validation` 中唯一的 `sunny` 日 `validation_000`，逐日 CSV SHA-256 为 `9471639a529f1662ad2c84dca8f9514ca207de50b6ae964397ac100442b87ef8`。环境用 DSS 负荷铭牌及既有分组映射，模型无 PV。时钟从 0 秒开始，负荷输入按左端取样，最后区间于 86400 秒自然终止。
- **初态。** 复位种子 `17`。C844 和 C848 均投入，六个执行绕组均在 1.0 p.u.，两台储能均为 50% SOC。底板、叠加层、动作与观测清单、解析后的环境配置和负荷分组均在轨迹头绑定摘要。
- **权限。** OpenDSS 快照自动控制处于 `OFF`。十个离散槽按 [动作表](fixed-actions.csv) 表头排序，依次是 2 台电容、6 个二号执行绕组、2 台储能。电容取 0/1。绕组的 0–32 索引映射至 0.90–1.10 p.u. 的原生分接档。储能的 0–32 索引映射至 −100 到 +100 kW 的请求值，索引 16 为空闲。每个区间一次提交整帧。历史候选 `c07bfe27` 的 PPO 只控制六个绕组，权重及对照工况请按该候选自身的案例契约解释。
- **来源与分发。** 新脚本、手写动作表和黄金轨迹沿用 PowerZoo [包元数据](../../../setup.py)标注的 MIT。约 73 kB 的 [黄金轨迹](native-reference.json)由项目的合成器和项目已有 IEEE34 适配电路生成。上游馈线原件继续由 [#70 的来源登记](../../../scenarios/vvc/cases.yaml)指向上游，分发范围沿用[算例库说明](../../vvc-case-library.md)。提交中的数据文件仅为动作索引及仿真量测，生成的 DSS 副本和时序目录留在运行输出中。

## 字段与验收容差

`initial` 单独记录复位潮流。轨迹的 `intervals` 按 `start_s` 顺序记录动作和该区间的求解结果。每个区间的 `time_s` 是右端时钟，SOC 在 OpenDSS 完成一次区间能量推进后读取。逐相电压按 `header.phase_nodes` 的顺序记录，仅包含原生存在的 1/2/3 相。

| 字段 | 测点或含义 | 绝对容差 |
| --- | --- | ---: |
| `phase_voltage_pu` | 母线已有相的 p.u. 幅值 | 1e−6 p.u. |
| `regulator_tap_pu` | 原生执行绕组档位读回 | 1e−9 p.u. |
| `storage.*.requested_kw` | 动作索引换算后的有功请求 | 1e−9 kW |
| `storage.*.applied_kw` | 受铭牌、SOC 和区间长度限制后的下发值 | 1e−6 kW |
| `storage.*.terminal1_injection_kw_kvar` | 储能元件端口 1 实测 P/Q，向馈线注入为正 | 1e−3 kW / kvar |
| `source_import_kw_kvar` | 馈线源端 `Vsource.source:1` 实测 P/Q，主网向馈线供给为正 | 1e−3 kW / kvar |
| `loss_kw_kvar`、`active_balance_error_kw` | 全电路损耗和有功平衡残差 | 1e−3 kW / kvar |
| `storage.*.soc` | 原生 `%stored` 除以 100 | 1e−7 |
| `reward` | 原生团队总奖励、三个分项及 MARL 边界广播的 float32 奖励 | 1e−5 |

容差为绝对值，无相对项。其余参与比较的字段逐项相等，包括摘要、时钟、动作索引、电容状态、收敛及终止标志。`header.runtime` 记录平台、Python 和 DSS 版本，供复跑差异诊断。任一回放区间失衡超过 0.05 kW、求解失败或提前结束都会退出。场景在第 24 步返回 `terminated=True`，各步 `truncated=False`。

本参考于 Mac Studio 上由 Python 3.11.13、NumPy 1.26.4、Gymnasium 1.1.1、DSS-Python 0.15.7／DSS C-API 0.14.5 生成。24 个区间均收敛，共 2,280 个相区间读数，最大有功平衡残差约 6.2e−8 kW。首小时 Batt1 请求／下发／端口实测为 100／76／约 76 kW，区间末 SOC 为 10%。第三小时 Batt1 请求和下发均为 −100 kW，实测约 −96.9043 kW。源端 P/Q 用于核对馈线交换功率，储能 P/Q 由各自设备端口记录。这些读数用于检查接口一致性。

全新 Git 归档上用 Python 3.11.15 和 PyTorch 2.6.0 复跑时，输入摘要和量测数值与冻结轨迹逐项一致。下面两组候选各可完成回放，随后的 `check` 均退出 1，分别定位到动作表和逐日数据摘要。每组命令可单独执行。

```sh
sed '2s/^0,0,/0,1,/' docs/case-studies/vvc-ieee34/fixed-actions.csv > "$out/changed-actions.csv"
python -m scripts.cases.replay_ieee34_vvc run "$out/changed-action" --actions "$out/changed-actions.csv"
python -m scripts.cases.replay_ieee34_vvc check "$out/changed-action/trace.json"

python -m scripts.cases.replay_ieee34_vvc run "$out/changed-seed" --data-seed 118604
python -m scripts.cases.replay_ieee34_vvc check "$out/changed-seed/trace.json"
```

## 用同一动作表对拍 PettingZoo

用生成的 `replay.yaml` 配置另一入口，复位传 `seed=17, options={"scenario_index": 0}`。把 CSV 每行按表头映射成 `{设备 ID: 整数索引}`，一次提交十个键。用 `possible_agents` 核对顺序和 ID，再用各自的 `action_space(agent)` 校验索引。回放后的逐相读数和设备端口量测取自该次运行的原生物理状态，储能请求和下发取自 `info["control_trace"]`。逐智能体核对团队奖励、终止和截断标志。单独保留复位样本，汇总时每步只记一次团队奖励。可用脚本里的 `trace_header`、`snapshot`、`record_interval`、`write_trace` 序列化候选，再用 `check` 比较。

在当前主线可用下面的最小对照调用。测试夹具持有传给适配器的原生环境引用，以采集同一步的量测。

```sh
python - "$out/native" <<'PY'
from contextlib import closing
from pathlib import Path
import sys

from envs.vvc.parallel_adapter import VVCParallelAdapter
from scripts.cases.replay_ieee34_vvc import (
    ACTIONS, RESET_SEED, read_actions, record_interval, snapshot, trace_header, write_trace,
)
from utils.config_pipeline import ConfigLoader
from utils.envs_tools import make_power_env

output = Path(sys.argv[1])
config = ConfigLoader().load(experiment=str(output / "replay.yaml"))
wrapper = make_power_env(config.main_args["env"], config.env_args, rank=0, seed=RESET_SEED)
with closing(VVCParallelAdapter(wrapper)) as env:
    ids = env.possible_agents
    frames = read_actions(ACTIONS, ids, [env.action_space(a) for a in ids])
    env.reset(seed=RESET_SEED, options={"scenario_index": 0})
    core = wrapper.env
    header = trace_header(core, frames)
    phases = header["phase_nodes"]
    initial = snapshot(core, phases)
    intervals = []
    first = ids[0]
    for index, frame in enumerate(frames):
        actions = dict(reversed(list(zip(ids, frame))))
        _, rewards, terms, truncs, infos = env.step(actions)
        assert all(rewards[a] == rewards[first] for a in ids)
        assert all((terms[a], truncs[a]) == (terms[first], truncs[first]) for a in ids)
        intervals.append(record_interval(
            core, phases, frame, index, infos[first], rewards[first], terms[first], truncs[first],
        ))
    assert not env.agents
write_trace(output / "parallel.json", header, initial, intervals)
PY
python -m scripts.cases.replay_ieee34_vvc check "$out/native/parallel.json"
```

第三方训练验收的优先顺序是先用公共工厂重复该全天对拍，再冻结同权限的有序观测、动作、馈线、数据划分及工件摘要。随后使用有明确许可的第三方算法，小预算验证一次真实参数更新、保存及独立进程重载，并用单独保留的多日场景做最终评估。算法性能比较需明确预测信息、执行权限和动作时序。旧 IEEE13 PPO 的 `legacy_physics_only` 契约继续由[既有验收说明](../../vvc-acceptance-contract.md)维护。
