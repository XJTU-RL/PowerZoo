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


def pair(data, other):
    """只对同一输入、协议和时钟的两个冻结检查点开放策略比较。"""
    keys = (
        "scenario_id",
        "scenario_sha256",
        "dataset_sha256",
        "split",
        "seed",
        "horizon",
        "action_schema_sha256",
        "observation_schema_sha256",
    )
    a, b = data["meta"], other["meta"]
    if data["model"] != other["model"] or any(
        k not in a or a[k] != b.get(k) for k in keys
    ):
        raise ValueError("模型、场景、时钟或评估协议不一致")
    if (
        not a["parameter_digest"]
        or not b["parameter_digest"]
        or a["parameter_digest"] == b["parameter_digest"]
    ):
        raise ValueError("请选择两个不同的冻结检查点")
    for group in zip(
        data["candidate"], data["hold"], other["candidate"], other["hold"], strict=True
    ):
        if not group[0].get("loads") or any(
            f.get("loads") != group[0]["loads"] for f in group
        ):
            raise ValueError("逐区间负荷输入缺失或不同")
    return dict(data, alternate=other["candidate"], alternate_meta=b)
