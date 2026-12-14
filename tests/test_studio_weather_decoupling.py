"""Studio 三层解耦（算例底图 / 设备拓扑 / 环境天气）定向测试。"""

from contextlib import closing
from dataclasses import asdict

import pytest

from studio.adapters.powerzoo import NETWORKS, create
from studio.backend import Sessions
from studio.scenarios import BOUNDS, Weather, WeatherSeries


@pytest.mark.parametrize("network", ["13Bus", "34Bus", "123Bus"])
@pytest.mark.parametrize(
    "preset, kwargs, expect_pv, expect_wind",
    [
        ("base", dict(wind=False, weather=False), False, False),
        ("wind", dict(wind=True, weather=False), False, True),
        ("hybrid", dict(wind=False, weather=True), True, True),
    ],
)
def test_all_network_preset_combinations_converge(
    network, preset, kwargs, expect_pv, expect_wind
):
    pool = Sessions(create, NETWORKS)
    res = pool.handle("open", network=network, **kwargs)
    try:
        model, frame = res["model"], res["frame"]
        assert frame["converged"] is True
        assert model["preset"] == preset
        assert model["pv"] is expect_pv
        assert model["wind"] is expect_wind
        assert model["weather_bounds"] == BOUNDS
        assert (frame["weather"] is not None) is expect_pv
    finally:
        pool.handle("close", res["token"])


def test_native_feeder_weather_preserves_topology_and_csv():
    pool = Sessions(create, NETWORKS)
    opened = pool.handle("open", network="13Bus", wind=False, weather=False)
    token = opened["token"]
    try:
        base_model = opened["model"]
        base_frame = opened["frame"]
        assert base_model["preset"] == "base"
        assert base_frame["weather"] is None

        # 1) 在原生馈线上新增双端线路，确认 op=model 不会因 weather_bounds 误切成 hybrid
        plan = dict(
            base_model["plan"],
            changes=[
                dict(
                    kind="Line",
                    name="decouple_tie",
                    bus="Bus.671",
                    bus2="Bus.675",
                    phases=[1, 2, 3],
                    values={"Length": 0.25},
                )
            ],
        )
        modeled = pool.handle("model", token, base_frame["version"], plan=plan)
        assert modeled["model"]["preset"] == "base"
        assert modeled["model"]["pv"] is False
        assert modeled["model"]["wind"] is False
        assert "Line.decouple_tie" in modeled["model"]["devices"]
        assert "PVSystem.solar" not in modeled["model"]["devices"]

        # 2) 不重置拓扑直接在原生馈线开启天气（schedule=False 时无风光设备，潮流不变）
        w_off_sched = asdict(Weather(schedule=False, sun=900, speed=12))
        f_weather = pool.handle(
            "weather", token, modeled["frame"]["version"], **w_off_sched
        )["frame"]
        assert f_weather["weather"] is not None
        assert "wind_kw" not in f_weather["weather"]
        assert f_weather["grid"] == pytest.approx(modeled["frame"]["grid"])
        assert "Line.decouple_tie" in f_weather["readings"]

        # 3) 开启 schedule=True 时，气温与时段倍率真实改变负荷与网损
        w_on_sched = asdict(Weather(schedule=True, ambient=34, start_hour=14))
        f_sched = pool.handle(
            "weather", token, f_weather["version"], **w_on_sched
        )["frame"]
        assert f_sched["load"] != pytest.approx(f_weather["load"])
        assert "Line.decouple_tie" in f_sched["readings"]

        # 4) 在原生馈线直接导入气象 CSV 并导出校验
        csv_text = "\n".join(
            [
                "timestamp,poa_w_m2,air_c,wind_m_s",
                "2026-06-15T08:00:00+08:00,400,26,5",
                "2026-06-15T09:00:00+08:00,600,28,7",
            ]
        )
        f_csv = pool.handle(
            "scenario_csv",
            token,
            f_sched["version"],
            csv_text=csv_text,
            site="native_site",
            source="原生馈线合成 CSV",
            kind="synthetic",
        )["frame"]
        assert f_csv["weather"]["sun"] == pytest.approx(400.0)
        exported = pool.handle("export_weather", token, f_csv["version"])["series"]
        assert WeatherSeries(exported, 3600).sample(1)["ambient"] == pytest.approx(28.0)

        # 5) 关闭天气后保留所有建模设备
        f_closed = pool.handle("weather_off", token, f_csv["version"])["frame"]
        assert f_closed["weather"] is None
        assert "Line.decouple_tie" in f_closed["readings"]
    finally:
        pool.handle("close", token)


def test_wind_only_feeder_weather_drives_wind_without_pv():
    with closing(create(network="13Bus", wind=True, weather=False)) as box:
        assert box.description()["preset"] == "wind"
        assert box.description()["pv"] is False
        assert box.description()["wind"] is True
        f = box.run("weather", **asdict(Weather(speed=12, sun=900, schedule=False)))
        assert f["weather"]["wind_kw"] == pytest.approx(600.0)
        assert -f["readings"]["Generator.wind"]["powers"][0][0] > 500
        assert "PVSystem.solar" not in f["readings"]
        f_off = box.run("weather_off")
        assert f_off["weather"] is None
        assert abs(f_off["readings"]["Generator.wind"]["powers"][0][0]) < 1e-6
