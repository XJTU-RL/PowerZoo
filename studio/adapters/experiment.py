"""重建指定区间，先复现记录，再单独改动一个控制量。"""

from math import isclose

from envs.grid_common.measurements import voltage_summary
from .mapping import capture
from .simulation import Point, change, device_request


def reproduce(box, point, requests):
    box.restore(point)
    s = box.session
    s.begin_interval(point.seconds)
    s.apply(requests)
    s.solve()
    s.finish_interval()
    result = capture(s, box.devices, box.limits)
    voltages = {
        k: list(v["voltage"].values())
        for k, v in result["readings"].items()
        if "voltage" in v
    }
    stats = voltage_summary(voltages, *box.limits)
    return dict(result, trace=s.trace, violations=stats["voltage_violation_count"])


def check_origin(ref, actual):
    def close(x, y, tol):
        if not isclose(x, y, abs_tol=tol, rel_tol=0):
            raise ValueError(f"原区间复现超差，拒绝分支：{x} / {y}")

    for name in ("grid", "losses"):
        for x, y in zip(ref[name], actual[name], strict=True):
            close(x, y, 1e-4)
    for key, row in actual["readings"].items():
        old = ref["readings"][key]
        for name in ("soc", "tap", "state"):
            if name in row:
                close(old[name], row[name], 1e-7)
        for phase, value in row.get("voltage", {}).items():
            close(old["voltage"][str(phase)], value, 1e-7)


def experiment(factory, data, *, arm, version, key, value):
    if arm not in ("candidate", "hold", "alternate") or arm not in data:
        raise ValueError("未知策略")
    frames = data[arm]
    model = data["model"]
    if (
        type(version) is not int
        or not 1 <= version <= len(frames)
        or key not in model.get("interventions", {})
    ):
        raise ValueError("区间或受控设备无效")
    ref = frames[version - 1]
    box = factory(network=model["network"])
    try:
        if (
            box.session.model_sha256 != model["sha"]
            or box.session.step_seconds != model["step"]
            or box.limits != model["limits"]
        ):
            raise ValueError("本机模型、限制或时间步与录制不一致")
        soc = (
            box.initial.soc
            if version == 1
            else {
                k: frames[version - 2]["readings"]["Storage." + k]["soc"]
                for k in box.initial.soc
            }
        )
        point = Point({}, ref["seconds"] - model["step"], soc, None)
        change(point, box.specs, key, value)
        loads = ref.get("loads", {})
        if set(loads) != {"Load." + n for n in box.session.loads} or set(
            ref["trace"]
        ) != set(model["interventions"]):
            raise ValueError("录制未覆盖本机全部输入")
        requests = dict(loads, **{k: t["requested"] for k, t in ref["trace"].items()})
        check_origin(ref, reproduce(box, point, requests))
        requests[key] = device_request(box.session, key, value)
        return dict(reproduce(box, point, requests), version=version)
    finally:
        box.close()
