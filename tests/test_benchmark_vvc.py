"""通过公开 CLI 复验双馈线协议，验证失败信号和输出保护。"""

import json

import pytest

from benchmarks.vvc import CASES, DAYS, PROTOCOL, _complete
from scripts.benchmarks.benchmark_vvc import main


def test_standard_benchmark_replays_all_arms_and_protects_existing_outputs(tmp_path):
    output = tmp_path / "VVC suite"
    assert main(["--output", str(output)]) == 0
    index = output / "benchmark.json"
    saved = index.read_bytes()
    report = json.loads(saved)
    assert report["protocol"] == PROTOCOL
    assert report["complete"] is True
    assert set(report["cases"]) == set(CASES)
    for case in report["cases"].values():
        assert case["thermal_limits"] in ("unverified", "no_sourced_limits")
        assert set(case["arms"]) == {"hold", "voltage_rule", "native"}
        for name, item in case["arms"].items():
            ledger = json.loads((output / item["ledger"]).read_text(encoding="utf-8"))
            assert [row["scenario"] for row in ledger["episodes"]] == list(DAYS)
            assert all(row["split"] == "validation" for row in ledger["episodes"])
            summary = ledger["summary"]
            assert summary["voltage_valid_steps"] == 192
            assert summary["storage_throughput_kwh"] == pytest.approx(0, abs=1e-5)
            assert summary["terminal_soc_mean"] == pytest.approx(0.5)
            assert _complete(summary)
            assert not _complete({**summary, "balance_valid_steps": 0})
            if name == "hold":
                assert summary["tap_steps"] == pytest.approx(0)
                assert ledger["baseline"] is None
            else:
                assert ledger["baseline"]["comparable"]
                assert len(ledger["baseline"]["pairs"]) == len(DAYS)
                assert all(pair["comparable"] for pair in ledger["baseline"]["pairs"])
                hold = case["arms"]["hold"]["summary"]
                assert ledger["delta_vs_baseline"]["loss_kwh_diff"] == pytest.approx(
                    summary["loss_kwh"] - hold["loss_kwh"]
                )
            if name == "native":
                assert summary["tap_steps"] > 0
                assert summary["episode_reward_mean"] is None
                assert ledger["delta_vs_baseline"]["episode_reward_mean_diff"] is None

    with pytest.raises(SystemExit) as exc:
        main(["--output", str(output)])
    assert exc.value.code != 0
    assert saved == index.read_bytes()


def test_voltage_rule_obeys_mechanical_bounds_and_mask():
    from types import SimpleNamespace
    from evaluation.baselines import policy_for

    readings = [0.93]
    spaces = [SimpleNamespace(n=2), SimpleNamespace(n=3)]
    core = SimpleNamespace(
        controlled_regs=["r"],
        controlled_caps=["c"],
        pv_names=[],
        svg_names=[],
        agent_spaces=spaces,
        reg_act_num=3,
        config=SimpleNamespace(voltage_min=0.95, voltage_max=1.05),
        monitored_voltages=lambda kind, name: readings,
        obs={"reg_statuses": {"r": 0.5}, "cap_statuses": {"c": 0}},
        raise_direction=lambda name: 1,
    )
    choose = policy_for("voltage_rule", core, spaces, family="vvc")
    assert choose(None, None, True) == [[1], [2]]
    assert choose(None, [[1, 0], [1, 1, 0]], False) == [[0], [1]]
    core.raise_direction = lambda name: -1
    assert choose(None, None, False) == [[1], [0]]
    core.raise_direction = lambda name: 1
    readings[0] = 1.08
    assert choose(None, None, False) == [[0], [0]]
    with pytest.raises(ValueError, match="没有可行动作"):
        choose(None, [[0, 0], [1, 1, 1]], False)
