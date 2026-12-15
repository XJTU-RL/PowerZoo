"""生成 100 秒三分区合成天气情景。参数与适用范围见 studio/ZONE_WEATHER.md。"""

import argparse
import json
import math
from pathlib import Path
import random


# 光伏与风电额定交流功率、背景云量、风速、来向、气温、云团中心到达秒。
ZONES = {
    "IEEE34": (3000, 1500, 14, 6.2, 350, 27, 32),
    "IEEE13": (18000, 4000, 35, 8.1, 305, 25, 48),
    "IEEE37": (15000, 3000, 51, 9.6, 275, 24, 64),
}


def process(rng, tau):
    """每 5 秒采样的平稳相关噪声，标准差为 1。"""
    rho = math.exp(-5 / tau)
    x = rng.gauss(0, 1)
    values = [x]
    for _ in range(20):
        x = rho * x + math.sqrt(1 - rho**2) * rng.gauss(0, 1)
        values.append(x)
    return values


def weather(config, t, delay=0, shade=0, breeze=0, turn=0, gust=0, thermal=0):
    pv, wind, background, speed, bearing, temp, arrival = config
    front = math.exp(-0.5 * ((t - arrival - delay) / 17) ** 2)
    cloud = min(100, max(0, background + 34 * front + shade))
    poa = 910 * (1 - 0.75 * (cloud / 100) ** 2)
    ambient = temp + thermal - 0.12 * front
    cell = ambient + 0.03 * poa
    solar = pv * 0.96 * poa / 1000 * (1 - 0.004 * (cell - 25))
    velocity = max(0, speed + 1.2 * front + breeze)
    fraction = min(1, max(0, (velocity**3 - 3**3) / (12**3 - 3**3)))
    return {
        "cloud_pct": round(cloud, 2),
        "wind_mps": round(velocity, 3),
        "wind_deg": round((bearing + 22 * front + turn) * 100) % 36000 / 100,
        "gust_mps": round(velocity + max(0, 1.6 + gust), 3),
        "poa_wm2": round(poa, 2),
        "temp_c": round(ambient, 3),
        "pv_kw": round(min(pv, max(0, solar)), 3),
        "wind_kw": round(wind * fraction if velocity < 25 else 0, 3),
    }


def scenario(seed):
    rng = random.Random(seed)
    shared_cloud = process(rng, 35)
    shared_wind = process(rng, 20)
    delay = rng.gauss(0, 4)
    stations = {}
    for name, config in ZONES.items():
        local_cloud = process(rng, 18)
        local_wind = process(rng, 9)
        direction = process(rng, 15)
        temperature = process(rng, 65)
        samples = []
        for i, t in enumerate(range(0, 101, 5)):
            realized = weather(
                config, t,
                delay=delay,
                shade=4 * shared_cloud[i] + 3 * local_cloud[i],
                breeze=0.4 * shared_wind[i] + 0.45 * local_wind[i],
                turn=4 * direction[i],
                gust=rng.gauss(0, 0.4),
                thermal=0.08 * temperature[i],
            )
            samples.append(dict(t_s=t, **realized, forecast=weather(config, t)))
        stations[name] = dict(pv_capacity_kw=config[0], wind_capacity_kw=config[1], samples=samples)
    return dict(
        schema="powerzoo.zone-weather.v1",
        source="synthetic",
        start="2026-06-15T12:30:00+08:00",
        seed=seed,
        stations=stations,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=5401)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("results/weather"))
    args = parser.parse_args()
    if args.count < 1 or not 0 <= args.seed <= 2**53 - args.count:
        parser.error("数量须为正整数，种子范围须在 0 至 2^53−1 内")
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in range(args.seed, args.seed + args.count):
        path = args.out / f"zone-weather-{seed}.json"
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(scenario(seed), stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(path)


if __name__ == "__main__":
    main()
