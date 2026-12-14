"""把指定 USCRN 站点的一天五分钟记录聚合到 weather/1，保留来源、质控与派生假设。"""

import argparse
from pathlib import Path
from datetime import datetime, timedelta
from contextlib import closing
from hashlib import sha256
import sys, json
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from powerzoo.core.scenarios import FORMAT, COLUMNS, WeatherSeries
from powerzoo.api import open_distribution

URL = "https://www.ncei.noaa.gov/pub/data/uscrn/products/subhourly01/2023/CRNS0101-05-2023-CO_Boulder_14_W.txt"
START = datetime.fromisoformat("2023-06-21T00:00:00-07:00")


def convert(data):
    by_time = {}
    for raw in data.decode("ascii").splitlines():
        row = raw.split()
        if len(row) != 23 or row[0] != "94075":
            raise ValueError("需要指定站点的 USCRN 23 列数据")
        key = row[3] + row[4]
        if key in by_time:
            raise ValueError("重复时间")
        by_time[key] = row
    rows = []
    rh = []
    for i in range(25):
        samples = []
        for tick in range(1, 13):
            stamp = START + timedelta(hours=i, minutes=tick * 5)
            r = by_time[stamp.strftime("%Y%m%d%H%M")]
            if any(r[j] != "0" for j in (11, 16, 22)) or any(
                float(r[j]) <= -99 for j in (8, 9, 10, 15, 21)
            ):
                raise ValueError(f"{stamp} 缺测或未通过质量检查")
            samples.append(list(map(float, (r[8], r[9], r[10], r[15], r[21]))))
        air, rain, ghi, humidity, speed = zip(*samples)
        sun = max(0, mean(ghi))
        rh.append(mean(humidity))
        rows.append(
            [
                i * 3600,
                sun,
                mean(air),
                mean(speed),
                270,
                0,
                sum(rain),
                mean(air) + 0.03 * sun,
                "imputed",
            ]
        )
    series = dict(
        schema=FORMAT,
        kind="observed",
        source=URL,
        site="CO Boulder 14 W",
        start=START.isoformat(),
        columns=COLUMNS,
        step_s=3600,
        settings={},
        samples=rows,
    )
    WeatherSeries(series, 3600)
    return dict(
        series=series,
        settings=dict(
            site=series["site"],
            latitude=40.04,
            longitude=-105.54,
            day=172,
            wind_ref_m=1.5,
            humidity_series=rh,
            opacity=0,
            shade=0,
            wake=0,
        ),
        sha256=sha256(data).hexdigest(),
        derived=[
            "水平面辐照代替 POA，负辐照截零",
            "假设风向 270°、云量 0%，板温派生，整行标记 imputed",
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    station = convert(args.raw.read_bytes())
    args.output.write_text(
        json.dumps(station, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with closing(open_distribution()) as backend:
        for network in backend.networks:
            with closing(
                backend.create(network=network, weather=True, mode="native")
            ) as box:
                f = box.run(
                    "station", series=station["series"], settings=station["settings"]
                )
                for i in range(24):
                    assert f["weather"]["quality"] == "imputed" and f["converged"]
                    assert abs(f["balance_kw"]) < 0.001
                    f = box.run("step")
                print(
                    network, f["seconds"], f["case_hash"], f["violation_s"], flush=True
                )
