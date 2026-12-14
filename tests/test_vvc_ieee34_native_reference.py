"""IEEE 34 VVC 24 小时固定动作原生参考轨迹回归（含 Parallel 适配器对拍与负例）。"""

from contextlib import closing
from copy import deepcopy
import json

import pytest

from envs.vvc.parallel_adapter import VVCParallelAdapter
from scripts.cases.replay_ieee34_vvc import (
    ACTIONS,
    DATA_SEED,
    REFERENCE,
    RESET_SEED,
    compare,
    read_actions,
    record_interval,
    run,
    snapshot,
    trace_header,
    write_trace,
)
from utils.config_pipeline import ConfigLoader
from utils.envs_tools import make_power_env


def test_ieee34_native_reference_matches_frozen_trace_and_parallel_adapter(tmp_path):
    """原生 MARL 入口与 VVCParallelAdapter 反向键序提交均须严格匹配 24 步黄金参考。"""
    output = tmp_path / "native"
    trace_path = run(output, ACTIONS, DATA_SEED)
    expected = json.loads(REFERENCE.read_text(encoding="utf-8"))
    actual = json.loads(trace_path.read_text(encoding="utf-8"))
    compare(expected, actual)

    # 同一 replay.yaml 下用 VVCParallelAdapter 反向键序对拍 24 步
    config = ConfigLoader().load(experiment=str(output / "replay.yaml"))
    wrapper = make_power_env(
        config.main_args["env"], config.env_args, rank=0, seed=RESET_SEED
    )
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
            assert all(
                (terms[a], truncs[a]) == (terms[first], truncs[first]) for a in ids
            )
            intervals.append(
                record_interval(
                    core,
                    phases,
                    frame,
                    index,
                    infos[first],
                    rewards[first],
                    terms[first],
                    truncs[first],
                )
            )
        assert not env.agents

    parallel_path = output / "parallel.json"
    write_trace(parallel_path, header, initial, intervals)
    compare(expected, json.loads(parallel_path.read_text(encoding="utf-8")))


def test_ieee34_reference_rejects_action_data_and_voltage_tampering(tmp_path):
    """负例验证：篡改动作、数据种子或单个相电压超公差时 compare 必须失败。"""
    expected = json.loads(REFERENCE.read_text(encoding="utf-8"))

    # 1) 篡改动作表首行第一个电容动作
    altered_csv = tmp_path / "changed-actions.csv"
    lines = ACTIONS.read_text(encoding="utf-8").splitlines()
    assert lines[1].startswith("0,0,")
    lines[1] = "0,1," + lines[1][4:]
    altered_csv.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    altered_trace = json.loads(
        run(tmp_path / "changed-action", altered_csv, DATA_SEED).read_text(
            encoding="utf-8"
        )
    )
    with pytest.raises(ValueError, match="actions_sha256"):
        compare(expected, altered_trace)

    # 2) 变更合成数据种子
    shifted_trace = json.loads(
        run(tmp_path / "changed-seed", ACTIONS, DATA_SEED + 1).read_text(
            encoding="utf-8"
        )
    )
    with pytest.raises(ValueError, match=r"data\.entry\.sha256"):
        compare(expected, shifted_trace)

    # 3) 单个相电压超绝对公差 1e-6 pu
    perturbed = deepcopy(expected)
    perturbed["intervals"][0]["phase_voltage_pu"][0] += 5e-6
    with pytest.raises(ValueError, match="phase_voltage_pu"):
        compare(expected, perturbed)
