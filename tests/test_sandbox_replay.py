"""已录制的真实配对回放可独立读取，拒绝错帧和不完整文件。"""

import gzip
import json

import pytest

from envs.distribution_sandbox.__main__ import WEB
from envs.distribution_sandbox.record import validate


def test_bundled_short_run():
    data = json.loads(gzip.decompress((WEB / "demo.json.gz").read_bytes()))
    validate(data)
    assert data["meta"]["split"] == "validation"
    assert data["meta"]["data_source"] == "synthetic"
    assert data["meta"]["algo"] == "happo"
    for arm in ("candidate", "hold"):
        for f in data[arm]:
            volts = [
                v for r in f["readings"].values() for v in r.get("voltage", {}).values()
            ]
            low, high = data["model"]["limits"]
            assert f["violations"] == sum(not low <= v <= high for v in volts)
            for key, t in f["trace"].items():
                r = f["readings"][key]
                if key.startswith("Storage."):
                    assert -r["powers"][0][0] == pytest.approx(t["measured"]["kw"])
                else:
                    for k, v in t["measured"].items():
                        assert r[k] == pytest.approx(v)
    assert all(f["readings"]["Storage.batt1"]["soc"] == 0.5 for f in data["hold"])
    assert data["candidate"][-1]["readings"]["Storage.batt1"]["soc"] == pytest.approx(
        0.1
    )
    data["hold"][1]["seconds"] = 0
    with pytest.raises(ValueError, match="时间"):
        validate(data)
    data["hold"].pop()
    with pytest.raises(ValueError, match="缺帧"):
        validate(data)
