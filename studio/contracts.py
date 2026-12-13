"""Studio 与录制端共享的版本校验。不得引入求解和训练依赖。"""

import gzip
import json

PROTOCOL = 1


def load_recording(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        data = json.load(source)
    validate(data)
    return data


def validate(data):
    if (
        not isinstance(data, dict)
        or data.get("schema") != PROTOCOL
        or not data.get("model")
    ):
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
