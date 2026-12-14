"""气象 CSV 导入 v1：单位换算、时间戳/缺测校验与 OpenDSS/面板接入。"""

from contextlib import closing
import json
from pathlib import Path
import subprocess
import sys

import pytest

from studio.adapters.powerzoo import create
from studio.scenarios import WeatherSeries
from studio.weather_csv import parse_weather_csv

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = ROOT / "studio/examples/weather_sample.csv"


def test_sample_csv_conversions_and_cli(tmp_path):
    csv_text = SAMPLE_CSV.read_text(encoding="utf-8")
    series, report = parse_weather_csv(
        csv_text,
        site="sample_virtual_site",
        source="合成 CSV 示例 · 非真实观测",
        kind="synthetic",
    )
    checked = WeatherSeries(series, 3600)
    assert report["intervals"] == 4
    assert report["derived_panel"] is False
    assert set(report["visual_only_defaults"]) == {
        "wind_from_deg",
        "cloud_pct",
        "rain_mm_h",
    }
    assert checked.sample(0)["sun"] == pytest.approx(320.0)
    assert checked.sample(0)["speed"] == pytest.approx(4.0)
    assert checked.sample(1)["quality"] == "imputed"
    assert checked.sample(4)["sun"] == pytest.approx(980.0)

    out = tmp_path / "weather.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "studio.weather_csv",
            str(SAMPLE_CSV),
            "--site",
            "cli_site",
            "--source",
            "CLI 合成样例 · 非真实观测",
            "--kind",
            "synthetic",
            "-o",
            str(out),
        ],
        cwd=ROOT,
        check=True,
    )
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert WeatherSeries(loaded, 3600).sample(2)["speed"] == pytest.approx(6.0)


def test_unit_conversions_and_panel_derivation():
    csv_text = "\n".join(
        [
            "timestamp,poa_kw_m2,air_f,wind_mph",
            "2026-06-15T08:00:00Z,0.5,68,10",
            "2026-06-15T09:00:00Z,0.8,77,20",
        ]
    )
    series, report = parse_weather_csv(
        csv_text,
        site="conv_site",
        source="单位转换合成测试",
        kind="forecast",
    )
    assert series["start"] == "2026-06-15T08:00:00+00:00"
    assert report["derived_panel"] is True
    s0 = WeatherSeries(series, 3600).sample(0)
    assert s0["sun"] == pytest.approx(500.0)
    assert s0["ambient"] == pytest.approx(20.0)
    assert s0["speed"] == pytest.approx(4.4704)
    assert s0["panel"] == pytest.approx(20.0 + 0.03 * 500.0)


def test_missing_value_policies():
    # 第 2 行缺辐照，即使源表写了 observed，插补后也必须强制标为 imputed，未插补行保持 observed。
    csv_missing = "\n".join(
        [
            "timestamp,poa_w_m2,air_c,wind_m_s,quality",
            "2026-06-15T08:00:00+08:00,200,22,4,observed",
            "2026-06-15T09:00:00+08:00,,24,6,observed",
            "2026-06-15T10:00:00+08:00,600,26,8,observed",
        ]
    )
    with pytest.raises(ValueError, match="缺测"):
        parse_weather_csv(
            csv_missing, site="s1", source="合成缺测测试", kind="observed"
        )

    series, report = parse_weather_csv(
        csv_missing,
        site="s1",
        source="合成缺测测试",
        kind="observed",
        missing="interpolate",
    )
    assert report["imputed_rows"] == [3]
    checked = WeatherSeries(series, 3600)
    assert checked.sample(0)["quality"] == "observed"
    assert checked.sample(1)["sun"] == pytest.approx(400.0)
    assert checked.sample(1)["quality"] == "imputed"
    assert checked.sample(2)["quality"] == "observed"

    # 边界行缺测即使开启插补也必须拒绝（不外推也不填零）
    csv_boundary = "\n".join(
        [
            "timestamp,poa_w_m2,air_c,wind_m_s",
            "2026-06-15T08:00:00+08:00,200,22,4",
            "2026-06-15T09:00:00+08:00,400,24,",
        ]
    )
    with pytest.raises(ValueError, match="边界行"):
        parse_weather_csv(
            csv_boundary,
            site="s1",
            source="边界缺测测试",
            kind="synthetic",
            missing="interpolate",
        )


def test_timezone_and_timestamp_validation():
    naive_csv = "\n".join(
        [
            "timestamp,poa_w_m2,air_c,wind_m_s",
            "2026-06-15T08:00:00,200,22,4",
            "2026-06-15T09:00:00,400,24,5",
        ]
    )
    with pytest.raises(ValueError, match="时区"):
        parse_weather_csv(naive_csv, site="s1", source="无时区测试", kind="synthetic")

    series, report = parse_weather_csv(
        naive_csv,
        site="s1",
        source="显式时区测试",
        kind="synthetic",
        tz_offset="+08:00",
    )
    assert series["start"] == "2026-06-15T08:00:00+08:00"
    assert report["tz_applied"] == "UTC+08:00"


@pytest.mark.parametrize(
    "bad_csv, match",
    [
        (
            "timestamp,poa_w_m2,air_c,wind_m_s\nnot-a-date,200,22,4\n2026-06-15T09:00:00+08:00,400,24,5",
            "时间戳格式无效",
        ),
        (
            "timestamp,poa_w_m2,air_c,wind_m_s\n2026-06-15T08:30:00+08:00,200,22,4\n2026-06-15T09:30:00+08:00,400,24,5",
            "整点",
        ),
        (
            "timestamp,poa_w_m2,air_c,wind_m_s\n2026-06-15T08:00:00+08:00,200,22,4\n2026-06-15T08:00:00+08:00,400,24,5",
            "重复",
        ),
        (
            "timestamp,poa_w_m2,air_c,wind_m_s\n2026-06-15T08:00:00+08:00,200,22,4\n2026-06-15T10:00:00+08:00,400,24,5",
            "3600",
        ),
        (
            "timestamp,poa_w_m2,air_c,wind_fps\n2026-06-15T08:00:00+08:00,200,22,4\n2026-06-15T09:00:00+08:00,400,24,5",
            "不支持的列或单位",
        ),
        (
            "timestamp,poa_w_m2,air_c,wind_m_s,wind_km_h\n2026-06-15T08:00:00+08:00,200,22,4,14.4\n2026-06-15T09:00:00+08:00,400,24,5,18.0",
            "重复列",
        ),
        (
            "timestamp,ghi_w_m2,air_c,wind_m_s\n2026-06-15T08:00:00+08:00,200,22,4\n2026-06-15T09:00:00+08:00,400,24,5",
            "不支持的列或单位",
        ),
    ],
)
def test_reject_invalid_csv_inputs(bad_csv, match):
    with pytest.raises(ValueError, match=match):
        parse_weather_csv(bad_csv, site="s1", source="异常测试", kind="synthetic")


def test_scenario_csv_opendss_and_visual_isolation():
    base_csv = "\n".join(
        [
            "timestamp,poa_kw_m2,air_c,wind_km_h,wind_from_deg,cloud_pct,rain_mm_h",
            "2026-06-15T08:00:00+08:00,0.4,24,18,180,10,0",
            "2026-06-15T09:00:00+08:00,,26,36,180,10,0",
            "2026-06-15T10:00:00+08:00,0.8,28,25.2,180,10,0",
        ]
    )
    visual_changed_csv = "\n".join(
        [
            "timestamp,poa_kw_m2,air_c,wind_km_h,wind_from_deg,cloud_pct,rain_mm_h",
            "2026-06-15T08:00:00+08:00,0.4,24,18,45,95,60",
            "2026-06-15T09:00:00+08:00,,26,36,45,95,60",
            "2026-06-15T10:00:00+08:00,0.8,28,25.2,45,95,60",
        ]
    )
    with closing(create(weather=True)) as box_a, closing(create(weather=True)) as box_b:
        res_a = box_a.run(
            "scenario_csv",
            csv_text=base_csv,
            site="dss_site",
            source="OpenDSS 合成对照测试",
            kind="synthetic",
            missing="interpolate",
        )
        res_b = box_b.run(
            "scenario_csv",
            csv_text=visual_changed_csv,
            site="dss_site",
            source="OpenDSS 纯视觉隔离测试",
            kind="synthetic",
            missing="interpolate",
        )
        assert res_a["import_report"]["imputed_rows"] == [3]
        # 纯视觉列（风向/云量/雨强）不能改变实际潮流解
        assert res_a["grid"] == res_b["grid"]
        assert res_a["losses"] == res_b["losses"]
        assert res_a["readings"]["PVSystem.solar"] == res_b["readings"]["PVSystem.solar"]

        # 导出须符合 WeatherSeries，且终点预览不构成第 3 个推进区间
        exported = box_a.export_weather()
        assert WeatherSeries(exported, 3600).sample(1)["quality"] == "imputed"
        step1 = box_a.run("step")
        assert step1["weather"]["quality"] == "imputed"
        assert step1["weather"]["sun"] == pytest.approx(600.0)
        assert step1["weather"]["wind_kw"] == pytest.approx(
            600 * (10.0**3 - 3**3) / (12**3 - 3**3)
        )
        step2 = box_a.run("step")
        assert step2["weather"]["index"] == 2
        with pytest.raises(ValueError, match="终点"):
            box_a.run("step")


def test_weather_csv_standalone_no_site_packages():
    check = """
from pathlib import Path
import sys
from studio.weather_csv import parse_weather_csv
text = Path("studio/examples/weather_sample.csv").read_text(encoding="utf-8")
series, report = parse_weather_csv(text, site="offline", source="离线测试", kind="synthetic")
assert report["intervals"] == 4
assert not {"dss", "torch", "envs", "utils", "studio.adapters"}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-S", "-c", check], cwd=ROOT, check=True)
