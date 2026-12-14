"""手动天气和可重演的逐区间扰动。参数均为沙盘实验假设。"""

from dataclasses import asdict, dataclass
from random import Random
from math import pi, sin
from copy import deepcopy
from datetime import datetime, timedelta
from hashlib import sha256
import json

from studio.device_data import IRRADIANCE_W_M2, PANEL_TEMPERATURES

OPTIONAL = {
    "direction": (0, 359),
    "cloud": (0, 100),
    "rain": (0, 80),
    "persistence": (0, 100),
    "sunrise": (0, 11),
    "sunset": (13, 23),
}
BOUNDS = {
    "sun": IRRADIANCE_W_M2,
    "ambient": (-20, 50),
    "speed": (0, 35),
    "spread": (0, 100),
    "seed": (0, 999999),
    **OPTIONAL,
}


@dataclass(frozen=True)
class Weather:
    sun: float = 800
    ambient: float = 24
    speed: float = 9
    spread: float = 0
    seed: int = 34
    schedule: bool = False
    cycle: bool = False
    start_hour: int = 12

    direction: float = 270
    cloud: float = 0
    rain: float = 0
    persistence: float = 0
    sunrise: float = 6
    sunset: float = 18

    def __post_init__(self):
        for name, (low, high) in BOUNDS.items():
            value = getattr(self, name)
            if type(value) not in (float, int) or not low <= value <= high:
                raise ValueError(f"{name} 超出天气范围 {low} 至 {high}")
        if (
            type(self.cycle) is not bool
            or type(self.start_hour) is not int
            or not 0 <= self.start_hour < 24
        ):
            raise ValueError("昼夜开关须为布尔值，起始小时须为 0–23 整数")
        if type(self.seed) is not int or type(self.schedule) is not bool:
            raise ValueError("随机种子应为整数，负荷时段开关应为布尔值")

    def sample(self, index):
        rng = Random(f"{self.seed}:{index}")
        lag = Random(f"{self.seed}:{index-1}")
        weight = self.persistence / 200

        def draw(name, width):
            low, high = BOUNDS[name]
            center = getattr(self, name)
            margin = width * self.spread / 100
            noise = (1 - weight) * rng.triangular(
                -margin, margin, 0
            ) + weight * lag.triangular(-margin, margin, 0)
            return min(high, max(low, center + noise))

        sun = draw("sun", 400)
        hour = (self.start_hour + index) % 24
        if self.cycle:
            sun *= (
                sin(pi * (hour - self.sunrise) / (self.sunset - self.sunrise))
                if self.sunrise < hour < self.sunset
                else 0
            )
        sun *= 1 - 0.75 * (self.cloud / 100) ** 3
        ambient = draw("ambient", 6)
        speed = draw("speed", 6)
        return dict(
            settings=asdict(self),
            sun=sun,
            ambient=ambient,
            speed=speed,
            panel=ambient + 0.03 * sun,
            direction=self.direction,
            cloud=self.cloud,
            rain=self.rain,
            quality="synthetic",
            index=index,
            hour=hour,
        )


COLUMNS = [
    "offset_s",
    "poa_w_m2",
    "air_c",
    "wind_m_s",
    "wind_from_deg",
    "cloud_pct",
    "rain_mm_h",
    "panel_c",
    "quality",
]
QUANTITIES = ("sun", "ambient", "speed", "direction", "cloud", "rain", "panel")
FORMAT = "powerzoo.weather/1"
KINDS = ("synthetic", "observed", "forecast", "reanalysis")


def digest(data):
    def canonical(value):
        if isinstance(value, dict):
            return {k: canonical(v) for k, v in value.items()}
        if isinstance(value, list):
            return [canonical(v) for v in value]
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return value

    raw = json.dumps(
        canonical(data),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return sha256(raw.encode()).hexdigest()


def generate(settings, hours=24):
    if type(hours) is not int or not 1 <= hours <= 168:
        raise ValueError("生成区间数须为 1–168")
    rows = []
    for i in range(hours + 1):
        sample = settings.sample(i)
        rows.append([i * 3600, *(sample[q] for q in QUANTITIES), "synthetic"])
    return dict(
        schema=FORMAT,
        kind="synthetic",
        source="PowerZoo Studio · synthetic v1",
        site="virtual",
        start=f"2026-01-01T{settings.start_hour:02}:00:00+08:00",
        step_s=3600,
        columns=COLUMNS.copy(),
        samples=rows,
        settings=asdict(settings),
    )


class WeatherSeries:
    """以本地带偏移时间为基准。最后一个边界样本只用于终点预览。"""

    def __init__(self, data, step_s):
        if (
            not isinstance(data, dict)
            or data.keys()
            != {
                "schema",
                "kind",
                "site",
                "source",
                "start",
                "step_s",
                "columns",
                "samples",
                "settings",
            }
            or data["schema"] != FORMAT
            or data["kind"] not in KINDS
            or data["columns"] != COLUMNS
            or type(data["step_s"]) is not int
            or data["step_s"] != step_s
            or step_s != 3600
        ):
            raise ValueError("天气协议、列名或整点步长不匹配")
        for k in ("site", "source", "start"):
            if not isinstance(data[k], str) or not 1 <= len(data[k].strip()) <= 160:
                raise ValueError("缺少站点、来源或起始时间")
        start = datetime.fromisoformat(data["start"])
        if (
            start.tzinfo is None
            or start.minute
            or start.second
            or start.microsecond
            or start.isoformat() != data["start"]
            or len(data["start"]) != 25
        ):
            raise ValueError("起点须带时区偏移且为整点")
        settings = data["settings"]
        if not isinstance(settings, dict) or settings.keys() - asdict(Weather()).keys():
            raise ValueError("未知天气设置")
        if data["kind"] != "synthetic" and settings.keys() - {
            "schedule",
            "cycle",
            "sunrise",
            "sunset",
        }:
            raise ValueError("外部数据只接受负荷和光照显示设置")
        self.settings = Weather(**settings)
        rows = data["samples"]
        if not isinstance(rows, list) or not 2 <= len(rows) <= 169:
            raise ValueError("需要 2–169 个边界样本")
        limits = dict(BOUNDS, panel=PANEL_TEMPERATURES)
        for i, row in enumerate(rows):
            if (
                not isinstance(row, list)
                or len(row) != len(COLUMNS)
                or type(row[0]) is not int
                or row[0] != i * step_s
                or row[-1] not in (data["kind"], "imputed")
            ):
                raise ValueError(f"第 {i+1} 行时间不连续或质量标记无效")
            for name, value in zip(QUANTITIES, row[1:-1], strict=True):
                low, high = limits[name]
                if type(value) not in (float, int) or not low <= value <= high:
                    raise ValueError(f"第 {i+1} 行 {name} 缺测或越界，禁止自动填零")
        self.start = start
        self.data = deepcopy(data)
        self.sha = digest(data)

    def sample(self, index):
        rows = self.data["samples"]
        if not 0 <= index < len(rows):
            raise ValueError("已到天气序列终点，请撤销、复位或更换序列")
        row = rows[index]
        stamp = self.start + timedelta(seconds=row[0])
        return dict(
            zip(QUANTITIES, row[1:-1]),
            settings=asdict(self.settings),
            index=index,
            hour=stamp.hour,
            timestamp=stamp.isoformat(),
            quality=row[-1],
            series=dict(
                sha256=self.sha,
                source=self.data["source"],
                site=self.data["site"],
                kind=self.data["kind"],
                intervals=len(rows) - 1,
            ),
        )


def wind_fraction(speed):
    if speed < 3 or speed >= 25:
        return 0
    return min(1, (speed**3 - 3**3) / (12**3 - 3**3))


# 类别、相对本馈线最大单台铭牌的比例下界、夜间/白天/晚间倍率、超过 25°C 后每升高一度的附加倍率。
PROFILES = (
    ("工厂", 0.35, (0.62, 1.08, 0.8), 0.003),
    ("办公楼", 0.13, (0.32, 1.04, 0.48), 0.012),
    ("商铺", 0.05, (0.25, 0.94, 1.12), 0.009),
    ("住宅", 0, (0.7, 0.74, 1.15), 0.008),
)


def load_profile(kw, peak_kw):
    return next(name for name, low, _, _ in PROFILES if kw >= low * peak_kw)


def factors(weather):
    if not weather or not weather["settings"]["schedule"]:
        return {}
    hour = weather["hour"]
    period = 0 if hour < 7 or hour >= 22 else 1 if hour < 18 else 2
    return {
        name: base[period] + max(0, weather["ambient"] - 25) * slope
        for name, _, base, slope in PROFILES
    }
