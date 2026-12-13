"""天气边界、同源跨网络验证及研究记录回放。"""

from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path

import pytest

from studio.scenarios import Weather, WeatherSeries, digest, generate
from studio.study import study
from studio.adapters.powerzoo import create

EXAMPLES = Path(__file__).resolve().parents[1] / "studio/examples"


def test_synthetic_inputs():
    settings = Weather(
        spread=65,
        seed=111,
        cycle=True,
        start_hour=23,
        schedule=True,
        persistence=60,
        cloud=45,
    )
    original = generate(settings)
    assert generate(settings) == original
    assert original["samples"][1][1] == 0
    assert original["samples"][13][1] > 0
    assert Weather(cloud=100).sample(1)["sun"] == 200
    loaded = WeatherSeries(original, 3600)
    assert loaded.sample(1)["timestamp"] == "2026-01-02T00:00:00+08:00"
    original["samples"][0][1] = 999
    assert loaded.sample(0)["sun"] == 0
    assert digest([1, 2.0]) == digest([1.0, 2])
    with pytest.raises(ValueError):
        WeatherSeries(original, 900)


@pytest.mark.parametrize(
    "problem",
    [
        "field",
        "unit",
        "time",
        "date",
        "source",
        "missing",
        "bad",
        "quality",
        "negative",
        "order",
    ],
)
def test_reject_invalid(problem):
    data = generate(Weather())
    row = data["samples"][1]
    if problem == "field":
        data["path"] = "network.dss"
    if problem == "unit":
        data["columns"][1] = "kW"
    if problem == "time":
        row[0] = 0
    if problem == "date":
        data["start"] = "2026-01-01T00:00:00"
    if problem == "source":
        data["site"] = ""
    if problem == "missing":
        row[1] = None
    if problem == "bad":
        row[3] = float("nan")
    if problem == "quality":
        row[-1] = "observed"
    if problem == "negative":
        row[6] = -1
    if problem == "order":
        data["samples"].reverse()
    with pytest.raises(ValueError):
        WeatherSeries(data, 3600)


def test_external_samples_are_not_resampled():
    # 受控协议夹具，模拟 forecast 来源，没有实测数据。
    data = generate(Weather(), 1)
    data.update(
        kind="forecast",
        settings={"cycle": True},
        start="2026-01-01T22:00:00+08:00",
        source="unit fixture",
    )
    data["samples"] = [
        [0, 500, 18, 12, 200, 100, 30, 40, "forecast"],
        [3600, 0, 19, 26, 90, 0, 0, 22, "imputed"],
    ]
    with closing(create(weather=True)) as b:
        first = b.run("scenario", series=data)
        assert first["weather"]["sun"] == 500 and first["weather"]["panel"] == 40
        assert first["weather"]["wind_kw"] == 600
        assert -first["readings"]["PVSystem.solar"]["powers"][0][0] > 100
        assert b.export_weather() == data
        end = b.run("step")
        assert end["weather"]["quality"] == "imputed"
        assert end["weather"]["wind_kw"] == 0
        assert abs(end["readings"]["PVSystem.solar"]["powers"][0][0]) < 1e-5
        broken = deepcopy(data)
        broken["samples"][0][1] = None
        with pytest.raises(ValueError, match="缺测"):
            b.run("scenario", series=broken)
        with pytest.raises(ValueError, match="终点"):
            b.run("step")
        assert b.frame == end
        assert b.run("undo")["readings"] == first["readings"]
        b.run("reset")
        assert b.frame["weather"].get("series") is None


def test_case_alignment_and_replay():
    data = generate(
        Weather(
            cycle=True, schedule=True, spread=30, seed=33, cloud=60, persistence=40
        ),
        2,
    )
    networks = ["13Bus", "34Bus", "123Bus"]
    rows = list(study(create, networks, data))
    assert len(rows) == 9
    assert len({row["model_sha256"] for row in rows[::3]}) == 3
    for i, name in enumerate(networks):
        case, first, second = rows[i * 3 : i * 3 + 3]
        assert case["network"] == name and case["weather_sha256"] == digest(data)
        assert first["frame"]["weather"] == rows[1]["frame"]["weather"]
        assert second["frame"]["weather"] == rows[2]["frame"]["weather"]
        assert second["end_s"] == 7200
        assert second["frame"]["seconds"] == first["end_s"] == 3600
        assert second["frame"]["converged"]
        with closing(create(network=name, weather=True)) as b:
            manual = b.run("weather", **data["settings"])
            assert first["frame"]["grid"] == manual["grid"]
            assert second["frame"]["grid"] == b.run("step")["grid"]


def test_commands_and_schema():
    data = json.loads((EXAMPLES / "weather.json").read_text(encoding="utf-8"))
    assert WeatherSeries(data, 3600).sample(0)["hour"] == 0
    data["samples"] = data["samples"][:3]
    with pytest.raises(ValueError, match="对齐"):
        list(study(create, ["13Bus"], data, commands=[{}]))
    actions = [{"Storage.batt1": 20}, {}]
    _, first, second = list(study(create, ["13Bus"], data, commands=actions))
    for row in (first, second):
        assert row["settlement"]["Storage.batt1"]["energy"]["ac_kwh"] == pytest.approx(
            20
        )
        assert row["frame"]["interval"] is None
        json.dumps(row, allow_nan=False)


def test_schema_matches_runtime():
    from studio.scenarios import BOUNDS, COLUMNS, FORMAT, QUANTITIES

    properties = json.loads(
        (EXAMPLES / "weather.schema.json").read_text(encoding="utf-8")
    )["properties"]
    assert properties["columns"]["const"] == COLUMNS
    assert properties["schema"]["const"] == FORMAT
    limits = properties["settings"]["properties"]
    for name, (low, high) in BOUNDS.items():
        assert [limits[name]["minimum"], limits[name]["maximum"]] == [low, high]
    row = properties["samples"]["items"]["prefixItems"]
    assert row[1:-2] == [limits[k] for k in QUANTITIES[:-1]]


def test_backend_factory_and_close():
    # 仅核对记录器的调用约定。物理正确性由独立 OpenDSS 测试覆盖。
    series = generate(Weather(), 1)
    calls = []

    class Source:
        def description(self):
            return {"sha": "fixture"}

        def run(self, op, **kwargs):
            calls.append(op)
            if op == "scenario":
                assert kwargs["series"] == series
                return dict(weather={"series": {"intervals": 1}}, seconds=0)
            assert op == "step"
            return dict(interval={}, seconds=3600)

        def close(self):
            calls.append("close")

    def factory(**kw):
        assert kw == dict(network="sample", weather=True, plan=None)
        return Source()

    case, record = study(factory, ["sample"], series)
    assert record["end_s"] == 3600 and case["model_sha256"] == "fixture"
    assert calls == ["scenario", "step", "close"]
