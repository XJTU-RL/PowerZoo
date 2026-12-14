"""Generate or check the fixed-action IEEE34 native VVC reference."""

import argparse
from contextlib import closing
import csv
from dataclasses import asdict, replace
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import platform

ROOT = Path(__file__).resolve().parents[2]
CASE_DOCS = ROOT / "docs/case-studies/vvc-ieee34"
ACTIONS = CASE_DOCS / "fixed-actions.csv"
REFERENCE = CASE_DOCS / "native-reference.json"
RESET_SEED = 17
DATA_SEED = 118603
STEPS = 24
STEP_SECONDS = 3600
BALANCE_LIMIT_KW = 0.05
SOURCE = "Vsource.source"

# All other fields, including action indices and input digests, compare exactly.
ABS_TOL = {
    "phase_voltage_pu": 1e-6,
    "regulator_tap_pu": 1e-9,
    "requested_kw": 1e-9,
    "applied_kw": 1e-6,
    "terminal1_injection_kw_kvar": 1e-3,
    "source_import_kw_kvar": 1e-3,
    "loss_kw_kvar": 1e-3,
    "active_balance_error_kw": 1e-3,
    "soc": 1e-7,
    "reward": 1e-5,
}


def digest(value):
    return sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def prepare_replay(output, data_seed):
    """Stage the registered case and keep every generated input under output."""
    import yaml

    from envs.grid_common.config import DataConfig
    from envs.grid_common.scenario import generate_dataset
    from scripts.cases.vvc_case_library import stage_reference
    from utils.config_pipeline import ConfigLoader

    output.mkdir()
    staged = stage_reference("ieee34", output / "case")
    loader = ConfigLoader()
    base = loader.load(experiment=str(staged)).env_args
    if (base["max_episode_steps"], base["data"]["step_seconds"]) != (
        STEPS,
        STEP_SECONDS,
    ):
        raise ValueError("IEEE34 reference requires 24 one-hour intervals")
    # With 8 days per split, the sunny filter leaves only validation_000.
    data = replace(
        DataConfig(**base["data"]),
        seed=data_seed,
        split="validation",
        scenario_names=["sunny"],
        episodes_per_split=8,
    )
    manifest = generate_dataset(output / "synthetic", data, STEPS)
    data = replace(
        data,
        path=str(manifest),
        manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
    )
    experiment = yaml.safe_load(staged.read_text(encoding="utf-8"))
    experiment["seed"]["seed"] = RESET_SEED
    experiment["env"]["data"] = asdict(data)
    path = output / "replay.yaml"
    path.write_text(yaml.safe_dump(experiment, sort_keys=False), encoding="utf-8")
    return loader.load(experiment=str(path))


def read_actions(path, device_ids, spaces):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = csv.reader(stream)
        if next(rows, None) != ["start_s", *device_ids]:
            raise ValueError("action header must match the ordered native device IDs")
        frames = []
        for index, row in enumerate(rows):
            if len(row) != len(device_ids) + 1:
                raise ValueError(f"action row {index + 1}: wrong number of columns")
            start_s, *actions = map(int, row)
            if start_s != index * STEP_SECONDS:
                raise ValueError(f"action row {index + 1}: incorrect start_s")
            if any(
                not space.contains(action) for space, action in zip(spaces, actions)
            ):
                raise ValueError(f"action row {index + 1}: action outside native space")
            frames.append(actions)
    if len(frames) != STEPS:
        raise ValueError(f"expected {STEPS} action rows, got {len(frames)}")
    return frames


def phase_values(core):
    return {
        f"{bus}.{phase}": value
        for bus, phases in core.physical_state.voltages_pu.items()
        for phase, value in phases.items()
    }


def snapshot(core, phase_nodes, control_trace=None):
    from dss.enums import ControlModes

    circuit, state = core.circuit, core.physical_state
    balance = state.active_balance_error_kw
    if (
        not circuit.native.Solution.Converged
        or circuit.native.Solution.ControlMode != ControlModes.Off
        or balance is None
        or not abs(balance) <= BALANCE_LIMIT_KW
    ):
        raise RuntimeError(
            f"invalid OpenDSS snapshot or unbalanced power at {state.time_s}s"
        )
    voltages = phase_values(core)
    if set(voltages) != set(phase_nodes):
        raise RuntimeError(f"voltage measurement points changed at {state.time_s}s")

    source_import = -circuit.powers(SOURCE, terminal=1)
    if not all(
        isclose(p, total, rel_tol=0, abs_tol=1e-6)
        for p, total in zip(source_import, state.grid_import)
    ):
        raise RuntimeError(
            f"source terminal disagrees with circuit total at {state.time_s}s"
        )

    storage = {}
    for name in core.bat_names:
        element = f"Storage.{name}"
        row = {
            "terminal1_injection_kw_kvar": list(state.injections[element]),
            "soc": state.storage_soc[name],
        }
        if control_trace is not None:
            command = control_trace[element]
            row.update(
                requested_kw=command["requested"]["kw"],
                applied_kw=command["applied"]["kw"],
            )
        storage[element] = row

    return {
        "time_s": state.time_s,
        "phase_voltage_pu": [voltages[node] for node in phase_nodes],
        "capacitor_state": {
            n: int(circuit.capacitor_state(n)[0]) for n in core.cap_names
        },
        "regulator_tap_pu": {n: circuit.regulator_tap(n) for n in core.reg_names},
        "storage": storage,
        "source_import_kw_kvar": source_import.tolist(),
        "loss_kw_kvar": list(state.losses),
        "active_balance_error_kw": balance,
    }


def record_interval(
    core, phase_nodes, action, index, info, shared_reward, terminated, truncated
):
    start_s, end_s = index * STEP_SECONDS, (index + 1) * STEP_SECONDS
    if info.get("physical_failure") or not info["dss_converged"]:
        raise RuntimeError(
            f"interval {index + 1}: {info.get('failure_reason', 'not converged')}"
        )
    if (
        float(core.current_row[0]) != start_s
        or info["time_s"] != end_s
        or core.physical_state.time_s != end_s
        or info["step"] != index + 1
        or info["terminated"] != terminated
        or info["truncated"] != truncated
        or terminated != (index + 1 == STEPS)
        or truncated
    ):
        raise RuntimeError(f"invalid clock or termination at interval {index + 1}")
    return {
        "start_s": start_s,
        "actions": action,
        **snapshot(core, phase_nodes, info["control_trace"]),
        "reward": {
            "total": info["reward_total"],
            "shared": shared_reward,
            "voltage": info["vol_reward"],
            "power_loss": info["powerloss_reward"],
            "control": info["ctrl_reward"],
        },
        "converged": info["dss_converged"],
        "terminated": terminated,
        "truncated": truncated,
    }


def trace_header(core, frames):
    physics = core.get_physics_manifest()
    resolved_env = asdict(core.config)
    # Keep input content bound across clean directories and across machines.
    del resolved_env["dss_folder"]
    del resolved_env["data"]["path"]
    if resolved_env.get("voltage_basis") == "phase_to_neutral":
        del resolved_env["voltage_basis"]
    if not resolved_env.get("components"):
        resolved_env.pop("components", None)
    mapping = {
        name: core.dataset.group_for(name, core.config.data.load_groups)
        for name in core.circuit.loads
    }
    return {
        "schema_version": 1,
        "case": "ieee34",
        "reset_seed": RESET_SEED,
        "environment_config_sha256": digest(resolved_env),
        "circuit": {
            key: physics[key]
            for key in (
                "master",
                "overlays",
                "input_files",
                "model_sha256",
                "action_schema",
                "action_schema_sha256",
                "observation_schema_sha256",
            )
        },
        "source_terminal": f"{SOURCE}:1",
        "actions_sha256": digest(frames),
        "data": {
            "origin": core.dataset.manifest["origin"],
            "generator": core.dataset.manifest["generator"],
            "manifest_sha256": core.dataset.sha256,
            "load_group_mapping_sha256": digest(mapping),
            "entry": core.entry,
        },
        "phase_nodes": sorted(phase_values(core)),
        "runtime": {
            "python": platform.python_version(),
            "os": platform.system(),
            "architecture": platform.machine(),
            "dss": physics["engine"],
        },
    }


def write_trace(path, header, initial, intervals):
    def encode(value):
        return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)

    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write('{"header":\n')
        stream.write(json.dumps(header, indent=2, sort_keys=True, allow_nan=False))
        stream.write(',\n"initial":\n' + encode(initial) + ',\n"intervals":[\n')
        stream.write(",\n".join(map(encode, intervals)))
        stream.write("\n]}\n")


def run(output, actions, data_seed):
    from utils.capabilities import device_layout
    from utils.envs_tools import make_power_env

    config = prepare_replay(output, data_seed)
    with closing(
        make_power_env(
            config.main_args["env"], config.env_args, rank=0, seed=RESET_SEED
        )
    ) as env:
        device_ids = device_layout(env).device_ids
        frames = read_actions(actions, device_ids, env.action_space)
        env.reset()
        core = env.env
        if (
            len(core.dataset.episodes) != 1
            or core.entry["id"] != "validation_000"
            or core.physical_state.time_s != 0
        ):
            raise RuntimeError("expected a reset at 0s on validation_000")
        header = trace_header(core, frames)
        phase_nodes = header["phase_nodes"]
        initial = snapshot(core, phase_nodes)
        intervals = []
        for index, frame in enumerate(frames):
            _, _, rewards, done, infos, _ = env.step(frame)
            info = infos[0]
            reward = float(rewards[0][0])
            if any(item != info for item in infos) or not (rewards == reward).all():
                raise RuntimeError(
                    "expected a shared reward and physics info for all devices"
                )
            if info.get("physical_failure"):
                raise RuntimeError(f"interval {index + 1}: {info['failure_reason']}")
            terminated, truncated = info["terminated"], info["truncated"]
            if not (done == (terminated or truncated)).all():
                raise RuntimeError("MARL done disagrees with termination flags")
            intervals.append(
                record_interval(
                    core, phase_nodes, frame, index, info, reward, terminated, truncated
                )
            )

    path = output / "trace.json"
    write_trace(path, header, initial, intervals)
    return path


def compare(expected, actual, path="$", tolerance=0.0):
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise ValueError(f"{path}: expected an object")
        if expected.keys() != actual.keys():
            missing = sorted(expected.keys() - actual.keys())
            extra = sorted(actual.keys() - expected.keys())
            raise ValueError(f"{path}: missing keys {missing}, extra keys {extra}")
        for key, value in expected.items():
            if path == "$.header" and key == "runtime":
                continue
            compare(value, actual[key], f"{path}.{key}", ABS_TOL.get(key, tolerance))
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise ValueError(f"{path}: expected an array of length {len(expected)}")
        for index, (value, candidate) in enumerate(zip(expected, actual)):
            compare(value, candidate, f"{path}[{index}]", tolerance)
    elif isinstance(expected, float) and type(actual) in (int, float):
        if not isclose(expected, actual, rel_tol=0, abs_tol=tolerance):
            raise ValueError(
                f"{path}: expected {expected}, got {actual} (abs tol {tolerance})"
            )
    elif type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"{path}: expected {expected!r}, got {actual!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser(
        "run", help="generate inputs and replay the native VVC entry"
    )
    generate.add_argument(
        "output", type=Path, help="new directory with an existing parent"
    )
    generate.add_argument("--actions", type=Path, default=ACTIONS)
    generate.add_argument("--data-seed", type=int, default=DATA_SEED)
    check = commands.add_parser(
        "check", help="compare a trace with the frozen native reference"
    )
    check.add_argument("trace", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "run":
            print(run(args.output.resolve(), args.actions, args.data_seed))
        else:
            expected = json.loads(REFERENCE.read_text(encoding="utf-8"))
            actual = json.loads(args.trace.read_text(encoding="utf-8"))
            compare(expected, actual)
            print(
                f"IEEE34 native reference matched ({len(expected['intervals'])} intervals)"
            )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"IEEE34 replay: {exc}\n")


if __name__ == "__main__":
    main()
