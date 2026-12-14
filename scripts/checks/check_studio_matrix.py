"""冻结本地策略，在独立会话下穿越负荷，检查控制权、时钟、结算与同刻保持组。"""

from contextlib import closing
import json
from pathlib import Path
import sys
import argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from powerzoo.api import open_distribution


def check_rewards(policy):
    """在检查专用的 VVC 会话跑满一个回合，与训练端逐项交叉核对。"""
    from powerzoo.backends.opendss.mapping import capture_state, catalog
    import numpy as np

    core = policy.env.env
    core.reset()
    c = core.circuit
    devices = catalog(c)

    def packet():
        frame = capture_state(
            c,
            devices,
            (core.config.voltage_min, core.config.voltage_max),
            core.physical_state,
        )
        frame.update(
            trace=c.trace,
            weather=dict(sun=core.current_row[4] * 1000, panel=core.current_row[5]),
        )
        return frame

    errors = []
    for step in range(core.horizon):
        f = packet()
        d = policy.decide(f)
        raw = np.array(d["outputs"])
        action = (
            policy.adapter.device_actions(raw)
            if policy.central
            else raw.astype(int).tolist()
        )
        _, reward, done, info = core.step(action)
        assert not info.get("physical_failure") and done == (step + 1 == core.horizon)
        after = packet()
        after["seconds"] = step * c.step_seconds
        score = policy.score(
            d["prior_status"], after, settled_soc=core.physical_state.storage_soc
        )
        errors.append(abs(reward - score["total"]))
        for name in ("vol_reward", "powerloss_reward", "ctrl_reward"):
            errors.append(abs(info[name] - score[name]))
    assert max(errors) < 1e-8, max(errors)
    return max(errors)


def sweep(path):
    with closing(open_distribution(controllers=path)) as backend:
        for network, pair in json.loads(path.read_text(encoding="utf-8")).items():
            for mode in (*pair, "manual", "native", "rule"):
                with closing(backend.create(network=network, mode=mode)) as box:
                    delta = check_rewards(box.policies[mode]) if mode in pair else None
                    for multiplier in (0.55, 0.7, 0.85, 1, 1.1, 1.2, 1.3):
                        before = box.frame
                        try:
                            f = box.run("preview", key="Load.*", value=multiplier)
                        except (ValueError, RuntimeError) as e:
                            assert box.frame is before
                            yield dict(
                                network=network,
                                mode=mode,
                                scale=multiplier,
                                error=str(e),
                            )
                            break
                        ver = box.version
                        held = box.study(backend.create, "ablate")
                        assert box.version == ver and box.frame is f
                        if mode in pair:
                            assert (
                                f["decision"]["weights"] and f["decision"]["commands"]
                            )
                        row = dict(
                            network=network,
                            mode=mode,
                            scale=multiplier,
                            sha=box.description()["sha"],
                            metrics=f["indicators"],
                            reward_max_error=delta,
                            held=held["held"]["violations"],
                            weights=(f["decision"] or {}).get("weights"),
                        )
                        try:
                            after = box.run("step")
                            assert after["seconds"] == f["seconds"] + 3600
                            if mode in pair:
                                score = after["settled"]["reward"]
                                assert (
                                    abs(
                                        score["total"]
                                        - sum(
                                            score[k]
                                            for k in (
                                                "vol_reward",
                                                "powerloss_reward",
                                                "ctrl_reward",
                                            )
                                        )
                                    )
                                    < 1e-9
                                )
                                row["reward"] = score["total"]
                        except (RuntimeError, ValueError) as e:
                            assert box.frame is f
                            yield dict(row, error=str(e))
                            break
                        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for path in args.manifests:
        for row in sweep(path):
            rows.append(dict(manifest=path.name, **row))
            print(
                path.name,
                row["network"],
                row["mode"],
                row["scale"],
                row.get("error", row.get("metrics", {}).get("violations")),
                flush=True,
            )
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf8")
