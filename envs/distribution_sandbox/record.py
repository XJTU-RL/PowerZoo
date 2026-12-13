"""在独立评估中记录成对的已结算帧。回放服务无需加载训练依赖或权重。"""

from copy import deepcopy
import gzip
import json

from .mapping import catalog, capture_state
from .simulation import controls, describe


class PairedRecording:
    def __init__(self, network):
        if network not in ("13Bus", "34Bus"):
            raise ValueError("沙盘仅支持 13Bus、34Bus")
        self.network = network
        self.model = None
        self.frames = {"candidate": [], "hold": []}

    def candidate(self, core, info, reward):
        self._record("candidate", core, info, reward)

    def hold(self, core, info, reward):
        self._record("hold", core, info, reward)

    def _record(self, arm, core, info, reward):
        s, state = core.circuit, core.physical_state
        frames = self.frames[arm]
        if (
            info.get("physical_failure")
            or not state.converged
            or not state.branches
            or state.total_load_kw is None
            or core.voltage_basis != "phase_to_neutral"
            or info["time_s"] != state.time_s
            or info["step"] != len(frames) + 1
        ):
            raise ValueError("沙盘要求收敛、连续的完整相对中性点量测帧")
        if not frames:
            devices = catalog(s)
            controls(s, devices)
            limits = [core.config.voltage_min, core.config.voltage_max]
            model = describe(s, devices, limits, self.network, {})
            model["start_s"] = float(core.profile[0, 0])
            if self.model and self.model != model:
                raise ValueError("两路回放静态模型不一致")
            self.model = model
        data = capture_state(s, self.model["devices"], self.model["limits"], state)
        frames.append(
            dict(
                data,
                version=info["step"],
                reward=float(reward),
                trace=deepcopy(info["control_trace"]),
                violations=info["voltage_violation_count"],
            )
        )

    def save(self, ledger, path):
        episode = ledger["episodes"][0]
        keys = (
            "mode",
            "algo",
            "split",
            "seed",
            "parameter_digest",
            "data_source",
            "dataset_sha256",
            "checkpoint_label",
            "parameter_unchanged",
        )
        meta = {k: ledger[k] for k in keys}
        for key in ("scenario_id", "scenario_sha256", "horizon"):
            meta[key] = episode[key]
        recording = dict(schema=1, model=self.model, meta=meta, **self.frames)
        validate(recording)
        payload = json.dumps(recording, allow_nan=False, separators=(",", ":")).encode()
        path.write_bytes(gzip.compress(payload, mtime=0))


def validate(data):
    if data.get("schema") != 1 or not data.get("model"):
        raise ValueError("不支持的沙盘回放格式")
    model = data["model"]
    count = data["meta"]["horizon"]
    if not count or model["controls"] or not data["meta"]["parameter_unchanged"]:
        raise ValueError("需要冻结参数的只读回放")
    for arm in ("candidate", "hold"):
        if len(data[arm]) != count:
            raise ValueError("配对回放缺帧")
        for i, frame in enumerate(data[arm], 1):
            expected = model["start_s"] + model["step"] * i
            if (
                frame["version"] != i
                or not frame["converged"]
                or frame["seconds"] != expected
                or frame["readings"].keys() != model["devices"].keys()
            ):
                raise ValueError(
                    f"回放帧的时间、收敛或设备清单无效：{arm} 第 {i} 帧，"
                    f"实际 {frame['seconds']} s，预期 {expected} s"
                )
